//! Ordered `fs-matdb` interface/material card bridge and checkpointed dry-tribology sessions.
//!
//! This module binds real immutable [`fs_matdb::InterfaceSystemCard`] and
//! [`fs_matdb::MaterialCard`] queries into `fs-tribo`'s dry-contact physics
//! while preserving every [`fs_matdb::PropertyUsageReceipt`], validity domain,
//! ordered surface identity, and honest uncertainty/authority ceiling:
//!
//! - Friction is queried exclusively from an ordered [`InterfaceSystemCard`]
//!   with an explicitly dry medium; swapping `(surface_a, surface_b)` changes
//!   the card content hash and ordered system identity.
//! - Kinetic-only cards (such as steady-sliding tribometer datasets with no
//!   static friction measurement) are bound as [`MatDbFrictionLaw::KineticOnly`]
//!   and refuse static/stick queries rather than fabricating `static_mu = kinetic_mu`.
//! - Hertz reduced modulus `E*` and effective radius `R*` are derived from
//!   checked elastic constants (`E > 0`, `-1 < nu < 0.5`) queried from real
//!   material cards with dimensional verification.
//! - Archard indentation hardness `H` requires a pressure-valued
//!   [`QuantityKind::IndentationHardness`] claim with its explicit
//!   [`HardnessTestContext`]; empirical dimensionless hardness scales (Rockwell,
//!   Vickers, Brinell, Knoop, Shore) are explicitly refused rather than converted
//!   by an empirical rule of thumb.
//! - Runtime tribology state (slip, work ledger, Archard wear volume, strict
//!   step sequence) lives in [`DryTribologySession`] and never inside `fs-matdb`.

use core::fmt;

use fs_matdb::{
    ClaimSet, HardnessTestContext, InterfaceSystemCard, MatDbError, MaterialAnswer, MaterialCard,
    PropertyKey, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_math::det;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};

use crate::{
    ArchardLaw, DissipationStep, DryInterfaceSystemCard, DryTangentialState, ExactlyOnceKeyError,
    ExactlyOnceKeyLedger, FrictionLaw, FrictionResponse, HeatPartition, HertzCylinderPlane,
    HertzSpherePlane, InputAuthority, InputProvenance, InterfaceMedium, InterfaceSystemRef,
    SurfaceThermalProperties, TangentialLaw, TangentialSlip, TangentialStep, TangentialStepInput,
    TriboError, WearAdvance, WearState, WorkLedger, checked_add, checked_mul, nonnegative_finite,
    positive_finite, scale_checked, stable_dot,
};

const PRESSURE_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const SPEED_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);
const INV_SPEED_DIMS: Dims = Dims([-1, 0, 1, 0, 0, 0]);
const THERMAL_CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);

const CHECKPOINT_MAGIC: u64 = 0x4653_5452_4942_4F31; // "FSTRIBO1"
const CHECKPOINT_SCHEMA_VERSION: u64 = 1;
const CHECKPOINT_WORD_LEN: usize = 16;

/// Typed refusal surface for the `fs-matdb` dry-tribology bridge and runtime session.
#[derive(Debug, Clone, PartialEq)]
pub enum MatDbTriboError {
    /// Underlying `fs-matdb` refusal (extrapolation outside validity, missing
    /// property, ambiguity, quantity/context mismatch).
    MatDb(MatDbError),
    /// Underlying `fs-tribo` physical or numerical refusal.
    Tribo(TriboError),
    /// The ordered interface card does not declare an explicitly dry medium or
    /// carries a lubricated/wet third body.
    NonDryMedium {
        /// Medium or third-body declaration that was refused.
        medium: String,
    },
    /// A required claim is absent from the card (never fabricated from another claim).
    MissingProperty {
        /// Missing property name.
        property: String,
        /// Explanation of why it cannot be inferred.
        detail: &'static str,
    },
    /// A queried property's SI dimensions disagree with the physical law.
    InvalidPropertyDims {
        /// Offending property name.
        property: String,
        /// Expected coherent SI dimensions.
        expected: Dims,
        /// Dimensions found on the card.
        found: Dims,
    },
    /// An empirical hardness scale (e.g. Rockwell C, Vickers, Brinell) was
    /// offered where Archard wear requires pressure-valued indentation hardness.
    EmpiricalHardnessScaleRefused {
        /// Offending property name.
        property: String,
        /// Reason empirical scale conversion is refused.
        detail: &'static str,
    },
    /// An elastic modulus, Poisson ratio, or radius violates physical admissibility.
    InvalidElasticConstant {
        /// Offending parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// A scalar runtime work or wear budget was exceeded before commit.
    BudgetExceeded {
        /// Name of the exhausted budget.
        budget: &'static str,
        /// Admitted ceiling.
        limit: f64,
        /// Observed candidate total.
        observed: f64,
    },
    /// The admitted step count budget was reached.
    StepBudgetExceeded {
        /// Maximum admitted steps.
        max_steps: usize,
    },
    /// Exactly-once step-key violation (duplicate, out-of-sequence, or capacity).
    KeyLedger(ExactlyOnceKeyError),
    /// Cooperative cancellation was observed before work or commit.
    Cancelled,
    /// A checkpoint word stream was truncated, tampered, or semantically invalid.
    MalformedCheckpoint {
        /// Diagnostic description.
        detail: &'static str,
    },
    /// Invalid wear-card parameters or authority declaration.
    WearAuthorityInvalid {
        /// Diagnostic description.
        detail: &'static str,
    },
}

impl fmt::Display for MatDbTriboError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MatDb(err) => write!(f, "fs-matdb refusal: {err}"),
            Self::Tribo(err) => write!(f, "fs-tribo refusal: {err}"),
            Self::NonDryMedium { medium } => {
                write!(f, "dry tribology refuses non-dry interface medium: {medium}")
            }
            Self::MissingProperty { property, detail } => {
                write!(f, "missing required property '{property}': {detail}")
            }
            Self::InvalidPropertyDims {
                property,
                expected,
                found,
            } => write!(
                f,
                "property '{property}' has dims {found:?}, expected {expected:?}"
            ),
            Self::EmpiricalHardnessScaleRefused { property, detail } => write!(
                f,
                "empirical hardness scale '{property}' refused for Archard wear: {detail}"
            ),
            Self::InvalidElasticConstant { field, value } => {
                write!(f, "invalid elastic/geometric parameter '{field}': {value}")
            }
            Self::BudgetExceeded {
                budget,
                limit,
                observed,
            } => write!(
                f,
                "tribology budget '{budget}' exceeded: observed {observed:e} > limit {limit:e}"
            ),
            Self::StepBudgetExceeded { max_steps } => {
                write!(f, "tribology step budget exceeded: max_steps={max_steps}")
            }
            Self::KeyLedger(err) => write!(f, "step key ledger refusal: {err:?}"),
            Self::Cancelled => write!(f, "tribology step cancelled before commit"),
            Self::MalformedCheckpoint { detail } => {
                write!(f, "malformed dry-tribology checkpoint: {detail}")
            }
            Self::WearAuthorityInvalid { detail } => {
                write!(f, "invalid Archard wear card: {detail}")
            }
        }
    }
}

impl std::error::Error for MatDbTriboError {}

impl From<MatDbError> for MatDbTriboError {
    fn from(value: MatDbError) -> Self {
        Self::MatDb(value)
    }
}

impl From<TriboError> for MatDbTriboError {
    fn from(value: TriboError) -> Self {
        Self::Tribo(value)
    }
}

impl From<ExactlyOnceKeyError> for MatDbTriboError {
    fn from(value: ExactlyOnceKeyError) -> Self {
        Self::KeyLedger(value)
    }
}

const WET_OR_LUBRICATED_TOKENS: [&str; 19] = [
    "lubricated",
    "lubricant",
    "lubrication",
    "oil",
    "oiled",
    "grease",
    "greased",
    "coolant",
    "water",
    "liquid",
    "fluid",
    "wet",
    "hydrodynamic",
    "elastohydrodynamic",
    "ehl",
    "mixed",
    "boundary",
    "aqueous",
    "slurry",
];

fn lowercase_alnum_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.to_ascii_lowercase())
        .collect()
}

/// Returns `true` iff `medium` explicitly names a dry interface and contains no
/// lubricated, fluid, grease, oil, coolant, or wet tokens.
#[must_use]
pub fn is_explicitly_dry_medium(medium: &str) -> bool {
    let tokens = lowercase_alnum_tokens(medium);
    let has_dry = tokens.iter().any(|tok| tok == "dry");
    let has_wet = tokens
        .iter()
        .any(|tok| WET_OR_LUBRICATED_TOKENS.contains(&tok.as_str()));
    has_dry && !has_wet
}

fn validate_dry_interface_context(card: &InterfaceSystemCard) -> Result<(), MatDbTriboError> {
    if !is_explicitly_dry_medium(card.medium()) {
        return Err(MatDbTriboError::NonDryMedium {
            medium: card.medium().to_owned(),
        });
    }
    if let Some(third_body) = card.third_body() {
        let tokens = lowercase_alnum_tokens(third_body);
        if tokens
            .iter()
            .any(|tok| WET_OR_LUBRICATED_TOKENS.contains(&tok.as_str()))
        {
            return Err(MatDbTriboError::NonDryMedium {
                medium: format!("third_body:{third_body}"),
            });
        }
    }
    Ok(())
}

fn format_hash_hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn query_scalar_with_dims(
    claims: &ClaimSet,
    property: &str,
    expected_dims: Dims,
    point: &QueryPoint,
    policy: SelectionPolicy,
    missing_detail: &'static str,
) -> Result<MaterialAnswer, MatDbTriboError> {
    let registered =
        claims
            .registered_quantity(property)
            .ok_or_else(|| MatDbTriboError::MissingProperty {
                property: property.to_owned(),
                detail: missing_detail,
            })?;
    if registered.dims() != expected_dims {
        return Err(MatDbTriboError::InvalidPropertyDims {
            property: property.to_owned(),
            expected: expected_dims,
            found: registered.dims(),
        });
    }
    let answer = if registered.semantic_type().is_some() {
        let key = PropertyKey::with_quantity(property, registered);
        claims.query_typed(&key, point, policy)?
    } else {
        claims.query(property, point, policy)?
    };
    if answer.evidence.value.dims != expected_dims {
        return Err(MatDbTriboError::InvalidPropertyDims {
            property: property.to_owned(),
            expected: expected_dims,
            found: answer.evidence.value.dims,
        });
    }
    if !answer.evidence.value.value.is_finite() {
        return Err(MatDbTriboError::Tribo(TriboError::InvalidInput {
            field: "matdb_property_value",
        }));
    }
    Ok(answer)
}

fn authority_from_answers(answers: &[MaterialAnswer]) -> InputAuthority {
    let all_observed_with_uncertainty = !answers.is_empty()
        && answers.iter().all(|ans| {
            ans.receipt.observation_backed
                && !matches!(ans.evidence.value.uncertainty, UncertaintyModel::Unstated)
        });
    if all_observed_with_uncertainty {
        InputAuthority::CallerDeclared
    } else {
        InputAuthority::Estimated
    }
}

/// Which dry-friction constitutive rung to query from an ordered [`InterfaceSystemCard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DryFrictionQuerySpec {
    /// Coulomb static + kinetic friction; refuses if either claim is absent.
    Coulomb {
        /// Property name for static friction coefficient (dimensionless).
        static_property: String,
        /// Property name for kinetic friction coefficient (dimensionless).
        kinetic_property: String,
    },
    /// Steady-sliding kinetic-only claim (refuses static/stick capacity queries).
    KineticOnly {
        /// Property name for kinetic friction coefficient (dimensionless).
        kinetic_property: String,
    },
    /// Linear velocity-dependent friction (`mu_zero + slope_per_speed * |v|`).
    VelocityDependent {
        /// Property name for static friction coefficient (dimensionless).
        static_property: String,
        /// Property name for zero-speed kinetic intercept (dimensionless).
        mu_zero_property: String,
        /// Property name for speed slope `[s/m]`.
        slope_property: String,
    },
    /// Exponential Stribeck decay plus viscous growth.
    Stribeck {
        /// Property name for static friction coefficient (dimensionless).
        static_property: String,
        /// Property name for kinetic friction coefficient (dimensionless).
        kinetic_property: String,
        /// Property name for Stribeck characteristic speed `[m/s]`.
        characteristic_speed_property: String,
        /// Property name for viscous traction growth per unit speed `[s/m]`.
        viscous_property: String,
    },
}

/// Resolved friction law bound from an ordered [`InterfaceSystemCard`].
#[derive(Debug, Clone, PartialEq)]
pub enum MatDbFrictionLaw {
    /// Complete friction rung with explicit static and kinetic parameters.
    Complete(FrictionLaw),
    /// Kinetic-only steady-sliding coefficient (no static stick capacity claimed).
    KineticOnly {
        /// Dimensionless kinetic friction coefficient.
        kinetic_mu: f64,
    },
}

/// Steady-sliding response for a kinetic-only interface card (no static limit fabricated).
#[derive(Debug, Clone, PartialEq)]
pub struct KineticSlidingResponse {
    /// Admitted dimensionless kinetic friction coefficient.
    pub kinetic_coefficient: f64,
    traction_n: [f64; 3],
    dissipated_power_w: f64,
    provenance: InputProvenance,
}

impl KineticSlidingResponse {
    /// Tangential sliding traction in newtons opposing relative slip velocity.
    #[must_use]
    pub const fn traction_n(&self) -> [f64; 3] {
        self.traction_n
    }

    /// Non-negative dissipated friction power in watts (`-F dot v`).
    #[must_use]
    pub const fn dissipated_power_w(&self) -> f64 {
        self.dissipated_power_w
    }

    /// Provenance retained from the ordered interface card.
    #[must_use]
    pub const fn provenance(&self) -> &InputProvenance {
        &self.provenance
    }
}

/// Receipt-bearing dry-friction binding resolved from an immutable [`InterfaceSystemCard`].
#[derive(Debug, Clone, PartialEq)]
pub struct MatDbDryFrictionBinding {
    card_hash: [u8; 32],
    interface: InterfaceSystemRef,
    law: MatDbFrictionLaw,
    answers: Vec<MaterialAnswer>,
}

impl MatDbDryFrictionBinding {
    /// BLAKE3 content hash of the exact ordered [`InterfaceSystemCard`].
    #[must_use]
    pub const fn card_hash(&self) -> [u8; 32] {
        self.card_hash
    }

    /// Ordered interface identity carrying the exact card hash and authority ceiling.
    #[must_use]
    pub const fn interface(&self) -> &InterfaceSystemRef {
        &self.interface
    }

    /// Resolved friction law (either complete or explicitly kinetic-only).
    #[must_use]
    pub const fn law(&self) -> &MatDbFrictionLaw {
        &self.law
    }

    /// Every `fs-matdb` [`MaterialAnswer`] (with `Evidence` and `PropertyUsageReceipt`)
    /// queried to construct this binding.
    #[must_use]
    pub fn answers(&self) -> &[MaterialAnswer] {
        &self.answers
    }

    /// `true` iff every underlying `fs-matdb` claim is backed by an observation dataset.
    #[must_use]
    pub fn all_observation_backed(&self) -> bool {
        !self.answers.is_empty()
            && self
                .answers
                .iter()
                .all(|ans| ans.receipt.observation_backed)
    }

    /// `true` iff every underlying `fs-matdb` claim carries a stated uncertainty model.
    #[must_use]
    pub fn all_stated_uncertainty(&self) -> bool {
        !self.answers.is_empty()
            && self
                .answers
                .iter()
                .all(|ans| !matches!(ans.evidence.value.uncertainty, UncertaintyModel::Unstated))
    }

    /// Extracts the complete [`FrictionLaw`], refusing if this binding is kinetic-only.
    pub fn complete_law(&self) -> Result<&FrictionLaw, MatDbTriboError> {
        match &self.law {
            MatDbFrictionLaw::Complete(law) => Ok(law),
            MatDbFrictionLaw::KineticOnly { .. } => Err(MatDbTriboError::MissingProperty {
                property: "static-friction-coefficient".to_owned(),
                detail: "kinetic-only interface card does not declare static friction capacity",
            }),
        }
    }

    /// Evaluates a complete friction law (sticking or sliding); refuses kinetic-only bindings.
    pub fn evaluate(
        &self,
        normal_force_n: f64,
        slip: TangentialSlip,
    ) -> Result<FrictionResponse, MatDbTriboError> {
        let law = self.complete_law()?;
        Ok(law.evaluate(&self.interface, normal_force_n, slip)?)
    }

    /// Evaluates steady sliding traction (`|v| > 0`), supporting both complete and
    /// kinetic-only interface cards without fabricating static capacity at rest.
    pub fn evaluate_sliding(
        &self,
        normal_force_n: f64,
        slip: TangentialSlip,
    ) -> Result<KineticSlidingResponse, MatDbTriboError> {
        self.interface.validate()?;
        nonnegative_finite(normal_force_n, "normal_force")?;
        let speed = slip.speed()?;
        if speed == 0.0 {
            return Err(MatDbTriboError::MissingProperty {
                property: "static-friction-coefficient".to_owned(),
                detail: "evaluate_sliding requires strictly positive slip speed",
            });
        }
        let kinetic_coefficient = match &self.law {
            MatDbFrictionLaw::Complete(law) => law.kinetic_coefficient(speed)?,
            MatDbFrictionLaw::KineticOnly { kinetic_mu } => {
                nonnegative_finite(*kinetic_mu, "kinetic_mu")?;
                *kinetic_mu
            }
        };
        let magnitude = checked_mul(kinetic_coefficient, normal_force_n, "friction_magnitude")?;
        let traction_n = scale_checked(slip.velocity_mps(), -magnitude / speed, "traction")?;
        let dissipated_power_w = -stable_dot(traction_n, slip.velocity_mps(), "friction_power")?;
        nonnegative_finite(dissipated_power_w, "friction_power")?;
        Ok(KineticSlidingResponse {
            kinetic_coefficient,
            traction_n,
            dissipated_power_w,
            provenance: self.interface.provenance().clone(),
        })
    }
}

/// Queries an ordered [`InterfaceSystemCard`] at `point` under `policy`,
/// preserving full `fs-matdb` receipts, validity checks, and system ordering.
pub fn query_dry_interface_card(
    card: &InterfaceSystemCard,
    point: &QueryPoint,
    policy: SelectionPolicy,
    spec: &DryFrictionQuerySpec,
) -> Result<MatDbDryFrictionBinding, MatDbTriboError> {
    validate_dry_interface_context(card)?;
    let claims = card.claims();
    let (law, answers) = match spec {
        DryFrictionQuerySpec::Coulomb {
            static_property,
            kinetic_property,
        } => {
            let static_ans = query_scalar_with_dims(
                claims,
                static_property,
                Dims::NONE,
                point,
                policy,
                "Coulomb law requires explicit static friction claim; never inferred from kinetic",
            )?;
            let kinetic_ans = query_scalar_with_dims(
                claims,
                kinetic_property,
                Dims::NONE,
                point,
                policy,
                "Coulomb law requires explicit kinetic friction claim",
            )?;
            let friction = FrictionLaw::Coulomb {
                static_mu: static_ans.evidence.value.value,
                kinetic_mu: kinetic_ans.evidence.value.value,
            };
            friction.validate()?;
            (
                MatDbFrictionLaw::Complete(friction),
                vec![static_ans, kinetic_ans],
            )
        }
        DryFrictionQuerySpec::KineticOnly { kinetic_property } => {
            let kinetic_ans = query_scalar_with_dims(
                claims,
                kinetic_property,
                Dims::NONE,
                point,
                policy,
                "kinetic-only query requires explicit kinetic friction claim",
            )?;
            let kinetic_mu = kinetic_ans.evidence.value.value;
            nonnegative_finite(kinetic_mu, "kinetic_mu")?;
            (MatDbFrictionLaw::KineticOnly { kinetic_mu }, vec![kinetic_ans])
        }
        DryFrictionQuerySpec::VelocityDependent {
            static_property,
            mu_zero_property,
            slope_property,
        } => {
            let static_ans = query_scalar_with_dims(
                claims,
                static_property,
                Dims::NONE,
                point,
                policy,
                "velocity-dependent law requires static friction claim",
            )?;
            let mu_zero_ans = query_scalar_with_dims(
                claims,
                mu_zero_property,
                Dims::NONE,
                point,
                policy,
                "velocity-dependent law requires zero-speed intercept claim",
            )?;
            let slope_ans = query_scalar_with_dims(
                claims,
                slope_property,
                INV_SPEED_DIMS,
                point,
                policy,
                "velocity-dependent law requires speed slope [s/m] claim",
            )?;
            let friction = FrictionLaw::VelocityDependent {
                static_mu: static_ans.evidence.value.value,
                mu_zero: mu_zero_ans.evidence.value.value,
                slope_per_speed: slope_ans.evidence.value.value,
            };
            friction.validate()?;
            (
                MatDbFrictionLaw::Complete(friction),
                vec![static_ans, mu_zero_ans, slope_ans],
            )
        }
        DryFrictionQuerySpec::Stribeck {
            static_property,
            kinetic_property,
            characteristic_speed_property,
            viscous_property,
        } => {
            let static_ans = query_scalar_with_dims(
                claims,
                static_property,
                Dims::NONE,
                point,
                policy,
                "Stribeck law requires static friction claim",
            )?;
            let kinetic_ans = query_scalar_with_dims(
                claims,
                kinetic_property,
                Dims::NONE,
                point,
                policy,
                "Stribeck law requires kinetic friction claim",
            )?;
            let speed_ans = query_scalar_with_dims(
                claims,
                characteristic_speed_property,
                SPEED_DIMS,
                point,
                policy,
                "Stribeck law requires characteristic speed [m/s] claim",
            )?;
            let viscous_ans = query_scalar_with_dims(
                claims,
                viscous_property,
                INV_SPEED_DIMS,
                point,
                policy,
                "Stribeck law requires viscous coefficient [s/m] claim",
            )?;
            let friction = FrictionLaw::Stribeck {
                static_mu: static_ans.evidence.value.value,
                kinetic_mu: kinetic_ans.evidence.value.value,
                characteristic_speed: speed_ans.evidence.value.value,
                viscous_per_speed: viscous_ans.evidence.value.value,
            };
            friction.validate()?;
            (
                MatDbFrictionLaw::Complete(friction),
                vec![static_ans, kinetic_ans, speed_ans, viscous_ans],
            )
        }
    };

    let card_hash = card.content_hash().0;
    let hash_hex = format_hash_hex(&card_hash);
    let ordered_system_id = format!(
        "{}:{}:{}@r{}[{}]->{}:{}:{}@r{}[{}]|env={}|medium={}|tb={}",
        card.surface_a().material.chemistry,
        card.surface_a().material.phase,
        card.surface_a().material.process,
        card.surface_a().material.revision,
        card.surface_a().texture_frame,
        card.surface_b().material.chemistry,
        card.surface_b().material.phase,
        card.surface_b().material.process,
        card.surface_b().material.revision,
        card.surface_b().texture_frame,
        card.environment(),
        card.medium(),
        card.third_body().unwrap_or("none"),
    );
    let authority = authority_from_answers(&answers);
    let interface = InterfaceSystemRef::new(
        ordered_system_id,
        card.history().to_owned(),
        format!("fs-matdb:interface:{hash_hex}"),
        authority,
        InterfaceMedium::Dry,
    )?;

    Ok(MatDbDryFrictionBinding {
        card_hash,
        interface,
        law,
        answers,
    })
}

/// Computes the Hertzian reduced elastic modulus
/// `E* = 1 / ((1 - nu_a^2) / E_a + (1 - nu_b^2) / E_b)` [Pa]
/// for two linear-elastic isotropic bodies (`E > 0`, `-1 < nu < 0.5`).
pub fn hertz_reduced_modulus_pa(
    young_a_pa: f64,
    poisson_a: f64,
    young_b_pa: f64,
    poisson_b: f64,
) -> Result<f64, MatDbTriboError> {
    for (field, val) in [("young_a_pa", young_a_pa), ("young_b_pa", young_b_pa)] {
        if !val.is_finite() || val <= 0.0 {
            return Err(MatDbTriboError::InvalidElasticConstant { field, value: val });
        }
    }
    for (field, val) in [("poisson_a", poisson_a), ("poisson_b", poisson_b)] {
        if !val.is_finite() || val <= -1.0 || val >= 0.5 {
            return Err(MatDbTriboError::InvalidElasticConstant { field, value: val });
        }
    }
    let compliance_a = ((1.0 - poisson_a) * (1.0 + poisson_a)) / young_a_pa;
    let compliance_b = ((1.0 - poisson_b) * (1.0 + poisson_b)) / young_b_pa;
    let total_compliance = compliance_a + compliance_b;
    let reduced = 1.0 / total_compliance;
    if !reduced.is_finite() || reduced <= 0.0 {
        return Err(MatDbTriboError::InvalidElasticConstant {
            field: "reduced_modulus_pa",
            value: reduced,
        });
    }
    Ok(reduced)
}

/// Computes the Hertzian effective radius `R*` [m] for a convex body of radius
/// `radius_a_m > 0` against either a flat plane (`radius_b_m = None`) or a
/// second curved body (`Some(r_b)` with positive convex or conforming concave
/// curvature `1/r_a + 1/r_b > 0`).
pub fn hertz_effective_radius_m(
    radius_a_m: f64,
    radius_b_m: Option<f64>,
) -> Result<f64, MatDbTriboError> {
    if !radius_a_m.is_finite() || radius_a_m <= 0.0 {
        return Err(MatDbTriboError::InvalidElasticConstant {
            field: "radius_a_m",
            value: radius_a_m,
        });
    }
    let Some(r_b) = radius_b_m else {
        return Ok(radius_a_m);
    };
    if !r_b.is_finite() || r_b == 0.0 {
        return Err(MatDbTriboError::InvalidElasticConstant {
            field: "radius_b_m",
            value: r_b,
        });
    }
    let curvature = 1.0 / radius_a_m + 1.0 / r_b;
    if !curvature.is_finite() || curvature <= 0.0 {
        return Err(MatDbTriboError::InvalidElasticConstant {
            field: "effective_curvature_1_per_m",
            value: curvature,
        });
    }
    let effective = 1.0 / curvature;
    if !effective.is_finite() || effective <= 0.0 {
        return Err(MatDbTriboError::InvalidElasticConstant {
            field: "effective_radius_m",
            value: effective,
        });
    }
    Ok(effective)
}

/// Receipt-bearing Hertz elastic geometry built from two [`MaterialCard`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct MatDbHertzBinding<G> {
    geometry: G,
    surface_a_card_hash: [u8; 32],
    surface_b_card_hash: [u8; 32],
    reduced_modulus_pa: f64,
    answers: [MaterialAnswer; 4],
}

impl<G: Copy> MatDbHertzBinding<G> {
    /// Constructed Hertz closed-form geometry (`HertzSpherePlane` or `HertzCylinderPlane`).
    #[must_use]
    pub const fn geometry(&self) -> G {
        self.geometry
    }

    /// Content hash of surface A's [`MaterialCard`].
    #[must_use]
    pub const fn surface_a_card_hash(&self) -> [u8; 32] {
        self.surface_a_card_hash
    }

    /// Content hash of surface B's [`MaterialCard`].
    #[must_use]
    pub const fn surface_b_card_hash(&self) -> [u8; 32] {
        self.surface_b_card_hash
    }

    /// Derived Hertzian reduced elastic modulus `E*` [Pa].
    #[must_use]
    pub const fn reduced_modulus_pa(&self) -> f64 {
        self.reduced_modulus_pa
    }

    /// The four underlying `fs-matdb` answers (`E_a`, `nu_a`, `E_b`, `nu_b`) with receipts.
    #[must_use]
    pub const fn answers(&self) -> &[MaterialAnswer; 4] {
        &self.answers
    }
}

fn query_elastic_pair(
    card_a: &MaterialCard,
    point_a: &QueryPoint,
    card_b: &MaterialCard,
    point_b: &QueryPoint,
    policy: SelectionPolicy,
    young_property: &str,
    poisson_property: &str,
) -> Result<(f64, [MaterialAnswer; 4]), MatDbTriboError> {
    let e_a = query_scalar_with_dims(
        card_a.claims(),
        young_property,
        PRESSURE_DIMS,
        point_a,
        policy,
        "Hertz contact requires Young's modulus [Pa] on body A",
    )?;
    let nu_a = query_scalar_with_dims(
        card_a.claims(),
        poisson_property,
        Dims::NONE,
        point_a,
        policy,
        "Hertz contact requires Poisson's ratio on body A",
    )?;
    let e_b = query_scalar_with_dims(
        card_b.claims(),
        young_property,
        PRESSURE_DIMS,
        point_b,
        policy,
        "Hertz contact requires Young's modulus [Pa] on body B",
    )?;
    let nu_b = query_scalar_with_dims(
        card_b.claims(),
        poisson_property,
        Dims::NONE,
        point_b,
        policy,
        "Hertz contact requires Poisson's ratio on body B",
    )?;
    let reduced_modulus_pa = hertz_reduced_modulus_pa(
        e_a.evidence.value.value,
        nu_a.evidence.value.value,
        e_b.evidence.value.value,
        nu_b.evidence.value.value,
    )?;
    Ok((reduced_modulus_pa, [e_a, nu_a, e_b, nu_b]))
}

/// Builds a [`HertzSpherePlane`] from two [`MaterialCard`]s, retaining all four
/// elastic property usage receipts.
#[allow(clippy::too_many_arguments)]
pub fn hertz_sphere_from_matdb(
    card_a: &MaterialCard,
    point_a: &QueryPoint,
    card_b: &MaterialCard,
    point_b: &QueryPoint,
    policy: SelectionPolicy,
    radius_a_m: f64,
    radius_b_m: Option<f64>,
    young_property: &str,
    poisson_property: &str,
) -> Result<MatDbHertzBinding<HertzSpherePlane>, MatDbTriboError> {
    let effective_radius = hertz_effective_radius_m(radius_a_m, radius_b_m)?;
    let (reduced_modulus_pa, answers) = query_elastic_pair(
        card_a,
        point_a,
        card_b,
        point_b,
        policy,
        young_property,
        poisson_property,
    )?;
    Ok(MatDbHertzBinding {
        geometry: HertzSpherePlane {
            effective_radius,
            reduced_modulus: reduced_modulus_pa,
        },
        surface_a_card_hash: card_a.content_hash().0,
        surface_b_card_hash: card_b.content_hash().0,
        reduced_modulus_pa,
        answers,
    })
}

/// Builds a [`HertzCylinderPlane`] from two [`MaterialCard`]s, retaining all
/// four elastic property usage receipts.
#[allow(clippy::too_many_arguments)]
pub fn hertz_cylinder_from_matdb(
    card_a: &MaterialCard,
    point_a: &QueryPoint,
    card_b: &MaterialCard,
    point_b: &QueryPoint,
    policy: SelectionPolicy,
    radius_a_m: f64,
    radius_b_m: Option<f64>,
    young_property: &str,
    poisson_property: &str,
) -> Result<MatDbHertzBinding<HertzCylinderPlane>, MatDbTriboError> {
    let effective_radius = hertz_effective_radius_m(radius_a_m, radius_b_m)?;
    let (reduced_modulus_pa, answers) = query_elastic_pair(
        card_a,
        point_a,
        card_b,
        point_b,
        policy,
        young_property,
        poisson_property,
    )?;
    Ok(MatDbHertzBinding {
        geometry: HertzCylinderPlane {
            effective_radius,
            reduced_modulus: reduced_modulus_pa,
        },
        surface_a_card_hash: card_a.content_hash().0,
        surface_b_card_hash: card_b.content_hash().0,
        reduced_modulus_pa,
        answers,
    })
}

/// Explicit D6 authority tier for an Archard wear-coefficient card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WearCardAuthority {
    /// Backed by an admitted external validation record at the stated regime.
    Validated,
    /// Estimated or literature-transferred wear coefficient with no validation claim.
    Estimated,
}

/// Checked Archard wear-coefficient card with explicit `Validated` or `Estimated` authority.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchardWearCard {
    law: ArchardLaw,
    authority: WearCardAuthority,
    source_id: String,
}

impl ArchardWearCard {
    /// Constructs a checked Archard wear card; refuses negative/non-finite `k` or blank source.
    pub fn new(
        wear_coefficient: f64,
        authority: WearCardAuthority,
        source_id: impl Into<String>,
    ) -> Result<Self, MatDbTriboError> {
        if !wear_coefficient.is_finite() || wear_coefficient < 0.0 {
            return Err(MatDbTriboError::WearAuthorityInvalid {
                detail: "wear_coefficient must be finite and non-negative",
            });
        }
        let source_id = source_id.into();
        if source_id.trim().is_empty() {
            return Err(MatDbTriboError::WearAuthorityInvalid {
                detail: "wear card requires a nonblank source_id",
            });
        }
        Ok(Self {
            law: ArchardLaw { wear_coefficient },
            authority,
            source_id,
        })
    }

    /// Underlying dimensionless [`ArchardLaw`].
    #[must_use]
    pub const fn law(&self) -> ArchardLaw {
        self.law
    }

    /// Explicit D6 authority (`Validated` or `Estimated`).
    #[must_use]
    pub const fn authority(&self) -> WearCardAuthority {
        self.authority
    }

    /// Source citation or card identifier.
    #[must_use]
    pub fn source_id(&self) -> &str {
        &self.source_id
    }
}

/// Receipt-bearing indentation hardness [Pa] queried from a [`MaterialCard`].
#[derive(Debug, Clone, PartialEq)]
pub struct MatDbArchardHardness {
    hardness_pa: f64,
    card_hash: [u8; 32],
    answer: MaterialAnswer,
}

impl MatDbArchardHardness {
    /// Positive indentation hardness `H` in pascals.
    #[must_use]
    pub const fn hardness_pa(&self) -> f64 {
        self.hardness_pa
    }

    /// Content hash of the wearing body's [`MaterialCard`].
    #[must_use]
    pub const fn card_hash(&self) -> [u8; 32] {
        self.card_hash
    }

    /// Underlying `fs-matdb` answer and usage receipt.
    #[must_use]
    pub const fn answer(&self) -> &MaterialAnswer {
        &self.answer
    }
}

/// Queries pressure-valued indentation hardness `H` [Pa] for Archard wear from
/// a [`MaterialCard`].
///
/// Empirical dimensionless hardness scales (Rockwell, Vickers, Brinell, Knoop,
/// Shore) and untyped dimensionless hardness numbers are explicitly refused:
/// this leaf never fabricates an empirical scale-to-Pascal conversion.
pub fn archard_hardness_from_matdb(
    card: &MaterialCard,
    property_name: &str,
    test_context: &HardnessTestContext,
    point: &QueryPoint,
    policy: SelectionPolicy,
) -> Result<MatDbArchardHardness, MatDbTriboError> {
    let registered = card
        .claims()
        .registered_quantity(property_name)
        .ok_or_else(|| MatDbTriboError::MissingProperty {
            property: property_name.to_owned(),
            detail: "Archard wear requires an indentation hardness [Pa] claim",
        })?;
    if let Some(sem) = registered.semantic_type()
        && matches!(sem.kind(), QuantityKind::Hardness(_))
    {
        return Err(MatDbTriboError::EmpiricalHardnessScaleRefused {
            property: property_name.to_owned(),
            detail: "empirical hardness scale cannot be silently converted to Pa for Archard wear",
        });
    }
    if registered.dims() == Dims::NONE {
        return Err(MatDbTriboError::EmpiricalHardnessScaleRefused {
            property: property_name.to_owned(),
            detail: "dimensionless hardness reading cannot be silently converted to Pa",
        });
    }
    let key = PropertyKey::with_quantity(
        property_name,
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::IndentationHardness,
            ValueForm::Static,
        )),
    )
    .with_hardness_test(test_context.clone())?;
    let answer = card.claims().query_typed(&key, point, policy)?;
    if answer.evidence.value.dims != PRESSURE_DIMS {
        return Err(MatDbTriboError::InvalidPropertyDims {
            property: property_name.to_owned(),
            expected: PRESSURE_DIMS,
            found: answer.evidence.value.dims,
        });
    }
    let hardness_pa = answer.evidence.value.value;
    positive_finite(hardness_pa, "hardness_pa")?;
    Ok(MatDbArchardHardness {
        hardness_pa,
        card_hash: card.content_hash().0,
        answer,
    })
}

/// Receipt-bearing surface thermal properties `(k, alpha = k/(rho*c_p))`
/// resolved from a [`MaterialCard`].
#[derive(Debug, Clone, PartialEq)]
pub struct MatDbSurfaceThermal {
    properties: SurfaceThermalProperties,
    card_hash: [u8; 32],
    answers: [MaterialAnswer; 3],
}

impl MatDbSurfaceThermal {
    /// Checked `(k, alpha)` pair for flash temperature and effusivity partitioning.
    #[must_use]
    pub const fn properties(&self) -> SurfaceThermalProperties {
        self.properties
    }

    /// Content hash of the source [`MaterialCard`].
    #[must_use]
    pub const fn card_hash(&self) -> [u8; 32] {
        self.card_hash
    }

    /// The three underlying `fs-matdb` answers (`k`, `rho`, `c_p`) with receipts.
    #[must_use]
    pub const fn answers(&self) -> &[MaterialAnswer; 3] {
        &self.answers
    }
}

/// Queries thermal conductivity `k`, density `rho`, and specific heat `c_p`
/// from a [`MaterialCard`] and derives `alpha = k / (rho * c_p)` with receipts.
pub fn surface_thermal_from_matdb(
    card: &MaterialCard,
    point: &QueryPoint,
    policy: SelectionPolicy,
    conductivity_property: &str,
    density_property: &str,
    specific_heat_property: &str,
) -> Result<MatDbSurfaceThermal, MatDbTriboError> {
    let k_ans = query_scalar_with_dims(
        card.claims(),
        conductivity_property,
        THERMAL_CONDUCTIVITY_DIMS,
        point,
        policy,
        "thermal flash/partition requires thermal conductivity [W/(m K)]",
    )?;
    let rho_ans = query_scalar_with_dims(
        card.claims(),
        density_property,
        DENSITY_DIMS,
        point,
        policy,
        "thermal flash/partition requires density [kg/m^3]",
    )?;
    let cp_ans = query_scalar_with_dims(
        card.claims(),
        specific_heat_property,
        SPECIFIC_HEAT_DIMS,
        point,
        policy,
        "thermal flash/partition requires specific heat capacity [J/(kg K)]",
    )?;
    let k = k_ans.evidence.value.value;
    let rho = rho_ans.evidence.value.value;
    let cp = cp_ans.evidence.value.value;
    positive_finite(k, "conductivity_w_per_m_k")?;
    positive_finite(rho, "density_kg_per_m3")?;
    positive_finite(cp, "specific_heat_j_per_kg_k")?;
    let volumetric_heat_capacity = checked_mul(rho, cp, "volumetric_heat_capacity")?;
    let alpha = k / volumetric_heat_capacity;
    positive_finite(alpha, "diffusivity_m2_per_s")?;
    let properties = SurfaceThermalProperties::new(k, alpha)?;
    Ok(MatDbSurfaceThermal {
        properties,
        card_hash: card.content_hash().0,
        answers: [k_ans, rho_ans, cp_ans],
    })
}

/// Explicit runtime ceilings for a [`DryTribologySession`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DryTribologyBudgets {
    /// Maximum admitted steps (strictly positive).
    pub max_steps: usize,
    /// Inclusive cumulative dissipated work ceiling [J] (finite, non-negative).
    pub max_dissipated_work_j: f64,
    /// Inclusive cumulative Archard wear volume ceiling [m^3] (finite, non-negative).
    pub max_wear_volume_m3: f64,
}

impl DryTribologyBudgets {
    /// Validates that every budget ceiling is finite and physically admissible.
    pub fn validate(self) -> Result<(), MatDbTriboError> {
        if self.max_steps == 0 {
            return Err(MatDbTriboError::KeyLedger(ExactlyOnceKeyError::ZeroCapacity));
        }
        nonnegative_finite(self.max_dissipated_work_j, "max_dissipated_work_j")?;
        nonnegative_finite(self.max_wear_volume_m3, "max_wear_volume_m3")?;
        Ok(())
    }
}

/// One atomically committed dry-tribology runtime step result.
#[derive(Debug, Clone, PartialEq)]
pub struct DryTribologyStepResult {
    /// Accepted monotone step key.
    pub step_id: u64,
    /// Resolved tangential contact step.
    pub tangential: TangentialStep<DryTangentialState>,
    /// Partitioned dissipation increment committed into the work ledger.
    pub dissipation: DissipationStep,
    /// Archard wear increment committed into the wear state.
    pub wear: WearAdvance,
    /// Unsigned sliding increment `|du|` [m] accumulated on this step.
    pub sliding_distance_m: f64,
}

/// Runtime-owned stateful dry-tribology session (completely separate from `fs-matdb`).
///
/// Tracks tangential slip state, cumulative work/heat partition ledger,
/// cumulative Archard wear volume, cumulative sliding distance, and a strict
/// exactly-once step sequence with atomic rollback on any failure or cancellation.
#[derive(Debug, Clone, PartialEq)]
pub struct DryTribologySession {
    tangential: DryTangentialState,
    work_ledger: WorkLedger,
    wear: WearState,
    keys: ExactlyOnceKeyLedger<u64>,
    total_sliding_distance_m: f64,
}

impl DryTribologySession {
    /// Starts a fresh zero-slip, zero-work, zero-wear session starting at `step_id = 0`.
    pub fn new(budgets: DryTribologyBudgets) -> Result<Self, MatDbTriboError> {
        budgets.validate()?;
        let keys = ExactlyOnceKeyLedger::strict_sequence(0_u64, budgets.max_steps)?;
        let initial_law = FrictionLaw::Coulomb {
            static_mu: 0.0,
            kinetic_mu: 0.0,
        };
        Ok(Self {
            tangential: initial_law.initial_state(),
            work_ledger: WorkLedger::default(),
            wear: WearState::default(),
            keys,
            total_sliding_distance_m: 0.0,
        })
    }

    /// Current tangential checkpoint state.
    #[must_use]
    pub const fn tangential_state(&self) -> &DryTangentialState {
        &self.tangential
    }

    /// Cumulative checked work/heat ledger.
    #[must_use]
    pub const fn work_ledger(&self) -> &WorkLedger {
        &self.work_ledger
    }

    /// Cumulative Archard wear volume state.
    #[must_use]
    pub const fn wear_state(&self) -> &WearState {
        &self.wear
    }

    /// Cumulative unsigned sliding distance [m].
    #[must_use]
    pub const fn total_sliding_distance_m(&self) -> f64 {
        self.total_sliding_distance_m
    }

    /// Number of accepted steps committed so far.
    #[must_use]
    pub fn committed_steps(&self) -> usize {
        self.keys.committed_count()
    }

    /// Next expected monotone step identifier.
    #[must_use]
    pub fn next_step_id(&self) -> Option<u64> {
        self.keys.strict_next_key().copied()
    }

    /// Advances friction, heat-partition ledger, and Archard wear atomically for `step_id`.
    ///
    /// Cancellation (`is_cancelled`), budget limits, card applicability, and
    /// key sequence are checked before committing; any refusal leaves `self`
    /// bitwise unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        step_id: u64,
        card: &DryInterfaceSystemCard,
        input: &TangentialStepInput,
        partition: HeatPartition,
        wear_card: &ArchardWearCard,
        hardness_pa: f64,
        budgets: DryTribologyBudgets,
        is_cancelled: impl Fn() -> bool,
    ) -> Result<DryTribologyStepResult, MatDbTriboError> {
        if is_cancelled() {
            return Err(MatDbTriboError::Cancelled);
        }
        budgets.validate()?;
        if self.keys.committed_count() >= budgets.max_steps {
            return Err(MatDbTriboError::StepBudgetExceeded {
                max_steps: budgets.max_steps,
            });
        }
        let next_key = step_id.checked_add(1);
        let next_keys = self.keys.advance(&step_id, next_key)?;

        let tangential = card.advance(&self.tangential, input)?;
        let dissipation = tangential.dissipation_step(partition)?;

        let mut next_ledger = self.work_ledger;
        next_ledger.record(dissipation)?;
        if next_ledger.dissipated_work_j() > budgets.max_dissipated_work_j {
            return Err(MatDbTriboError::BudgetExceeded {
                budget: "max_dissipated_work_j",
                limit: budgets.max_dissipated_work_j,
                observed: next_ledger.dissipated_work_j(),
            });
        }

        let sliding_distance_m =
            det::hypot(tangential.slip_increment_m[0], tangential.slip_increment_m[1]);
        nonnegative_finite(sliding_distance_m, "sliding_distance_m")?;
        let next_sliding_distance_m = checked_add(
            self.total_sliding_distance_m,
            sliding_distance_m,
            "total_sliding_distance_m",
        )?;

        let mut next_wear = self.wear;
        let wear = wear_card.law().advance(
            card.interface(),
            &mut next_wear,
            input.normal_n,
            sliding_distance_m,
            hardness_pa,
        )?;
        if next_wear.volume_m3() > budgets.max_wear_volume_m3 {
            return Err(MatDbTriboError::BudgetExceeded {
                budget: "max_wear_volume_m3",
                limit: budgets.max_wear_volume_m3,
                observed: next_wear.volume_m3(),
            });
        }

        if is_cancelled() {
            return Err(MatDbTriboError::Cancelled);
        }

        self.tangential = tangential.state.clone();
        self.work_ledger = next_ledger;
        self.wear = next_wear;
        self.keys = next_keys;
        self.total_sliding_distance_m = next_sliding_distance_m;

        Ok(DryTribologyStepResult {
            step_id,
            tangential,
            dissipation,
            wear,
            sliding_distance_m,
        })
    }

    /// Encodes the full session checkpoint into deterministic, integrity-checked 64-bit words.
    pub fn encode_checkpoint(&self) -> Result<Vec<u64>, MatDbTriboError> {
        let ExactlyOnceKeyLedger::StrictSequence {
            next,
            committed_count,
            maximum_committed,
        } = self.keys
        else {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "session key ledger must be strict sequence",
            });
        };
        let mut words = Vec::with_capacity(CHECKPOINT_WORD_LEN);
        words.push(CHECKPOINT_MAGIC);
        words.push(CHECKPOINT_SCHEMA_VERSION);
        if !self.tangential.encode(&mut words) {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "tangential state is not encodable",
            });
        }
        words.push(self.work_ledger.dissipated_work_j().to_bits());
        words.push(self.work_ledger.surface_a_heat_j().to_bits());
        words.push(self.work_ledger.surface_b_heat_j().to_bits());
        words.push(self.work_ledger.other_work_j().to_bits());
        words.push(self.wear.volume_m3().to_bits());
        words.push(self.total_sliding_distance_m.to_bits());
        words.push(next);
        words.push(committed_count as u64);
        words.push(maximum_committed as u64);
        let checksum = fnv1a_words(&words);
        words.push(checksum);
        debug_assert_eq!(words.len(), CHECKPOINT_WORD_LEN);
        Ok(words)
    }

    /// Decodes and validates a session checkpoint, refusing any tampered,
    /// non-finite, or closure-violating payload.
    pub fn decode_checkpoint(words: &[u64]) -> Result<Self, MatDbTriboError> {
        if words.len() != CHECKPOINT_WORD_LEN {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "unexpected checkpoint word count",
            });
        }
        if words[0] != CHECKPOINT_MAGIC {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "invalid checkpoint magic",
            });
        }
        if words[1] != CHECKPOINT_SCHEMA_VERSION {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "unsupported checkpoint schema version",
            });
        }
        let expected_checksum = fnv1a_words(&words[..CHECKPOINT_WORD_LEN - 1]);
        if words[CHECKPOINT_WORD_LEN - 1] != expected_checksum {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "checkpoint integrity checksum mismatch",
            });
        }
        let tangential =
            DryTangentialState::decode(&words[2..6]).ok_or(MatDbTriboError::MalformedCheckpoint {
                detail: "invalid tangential state words",
            })?;
        let work_ledger = WorkLedger::from_checked_totals(
            f64::from_bits(words[6]),
            f64::from_bits(words[7]),
            f64::from_bits(words[8]),
            f64::from_bits(words[9]),
        )?;
        let wear = WearState::new(f64::from_bits(words[10]))?;
        let total_sliding_distance_m = f64::from_bits(words[11]);
        nonnegative_finite(total_sliding_distance_m, "total_sliding_distance_m")?;
        let next = words[12];
        let committed_count = usize::try_from(words[13]).map_err(|_| {
            MatDbTriboError::MalformedCheckpoint {
                detail: "committed_count exceeds usize",
            }
        })?;
        let maximum_committed = usize::try_from(words[14]).map_err(|_| {
            MatDbTriboError::MalformedCheckpoint {
                detail: "maximum_committed exceeds usize",
            }
        })?;
        if maximum_committed == 0 || committed_count > maximum_committed {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "invalid strict-sequence step bounds",
            });
        }
        if next != committed_count as u64 {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "strict-sequence next key disagrees with committed_count",
            });
        }
        let net_slip = det::hypot(tangential.slip_m()[0], tangential.slip_m()[1]);
        if !net_slip.is_finite()
            || net_slip > total_sliding_distance_m * (1.0 + 64.0 * f64::EPSILON)
        {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "net slip magnitude exceeds total unsigned sliding distance",
            });
        }
        if committed_count == 0
            && (work_ledger.dissipated_work_j() != 0.0
                || wear.volume_m3() != 0.0
                || total_sliding_distance_m != 0.0
                || tangential.slip_m() != [0.0, 0.0]
                || tangential.contact_temperature_k().is_some())
        {
            return Err(MatDbTriboError::MalformedCheckpoint {
                detail: "zero-step checkpoint cannot carry nonzero accumulated state",
            });
        }
        Ok(Self {
            tangential,
            work_ledger,
            wear,
            keys: ExactlyOnceKeyLedger::StrictSequence {
                next,
                committed_count,
                maximum_committed,
            },
            total_sliding_distance_m,
        })
    }
}

fn fnv1a_words(words: &[u64]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}
