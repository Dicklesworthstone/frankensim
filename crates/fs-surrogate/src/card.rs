//! Learned-component evidence cards, registration gate, taint enforcement, and
//! proposer/authority separation (beads `frankensim-extreal-program-f85xj.14.1`
//! and `frankensim-extreal-program-f85xj.14.3`).
//!
//! Core doctrine ("ML proposes, certified numerics disposes"):
//! 1. Every learned artifact (surrogate, ROM, warm-start predictor, selector
//!    policy, anomaly detector, neural operator, classifier/ranker) MUST carry
//!    a validated [`LearnedComponentCard`] binding its training/evaluation
//!    corpus identities and partitions, validity domain, held-out metrics with
//!    explicit uncertainty (or `NO-DATA`), calibration status, physics-residual
//!    check, forbidden uses, known failures, named fallback/escalation policy,
//!    and content-addressed artifact digest.
//! 2. [`LearnedComponentRegistry`] refuses cardless components, detached
//!    artifact digests, direct or transitive validation-partition leakage
//!    ("taint"), and conflicting re-registrations.
//! 3. Learned outputs travel exclusively inside [`Proposal<T>`], whose
//!    authority ceiling is permanently capped at `<= ColorRank::Estimated` and
//!    offers no conversion into `Verified` / `Validated` authority. Acting on a
//!    proposal requires an independent classical verifier producing a
//!    [`VerifierReceipt<V>`], structurally blind to the proposer's score.

#![deny(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use fs_evidence::{Ambition, ColorRank, ModelCard, ProvenanceHash, ValidityDomain};

/// Maximum number of entries allowed in a single card collection field.
pub const MAX_CARD_COLLECTION_ITEMS: usize = 256;

/// Category of learned component governed by a [`LearnedComponentCard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LearnedComponentKind {
    /// Data-driven or physics-informed response-surface surrogate.
    Surrogate,
    /// Projection-based reduced-order model (POD, DMD, EDMD, DEIM, RB).
    ReducedOrderModel,
    /// Initial-guess predictor accelerating an iterative certified solver.
    WarmStartPredictor,
    /// Solver/preconditioner/branch selection heuristic.
    SelectorPolicy,
    /// Runtime drift or anomaly detector.
    AnomalyDetector,
    /// Spectral or neural operator mapping fields to fields.
    NeuralOperator,
    /// Learned classifier, ranker, or retrieval module.
    ClassifierRanker,
}

impl LearnedComponentKind {
    /// Stable lowercase identifier for canonical JSON and audit tables.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Surrogate => "surrogate",
            Self::ReducedOrderModel => "reduced-order-model",
            Self::WarmStartPredictor => "warm-start-predictor",
            Self::SelectorPolicy => "selector-policy",
            Self::AnomalyDetector => "anomaly-detector",
            Self::NeuralOperator => "neural-operator",
            Self::ClassifierRanker => "classifier-ranker",
        }
    }
}

/// Typed corpus partition role enforced on every dataset binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DataPartitionRole {
    /// Training rows used to fit model weights or bases.
    Training,
    /// Calibration rows used to tune hyperparameters or conformal quantiles.
    Calibration,
    /// Held-out validation rows strictly forbidden from training/calibration.
    Validation,
    /// Sealed blind-holdout rows strictly forbidden from training/calibration.
    BlindHoldout,
}

impl DataPartitionRole {
    /// Stable canonical label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Training => "training",
            Self::Calibration => "calibration",
            Self::Validation => "validation",
            Self::BlindHoldout => "blind-holdout",
        }
    }

    /// True iff this partition may feed training or calibration.
    #[must_use]
    pub const fn is_training_or_calibration(self) -> bool {
        matches!(self, Self::Training | Self::Calibration)
    }

    /// True iff this partition is a held-out evaluation split.
    #[must_use]
    pub const fn is_evaluation_holdout(self) -> bool {
        matches!(self, Self::Validation | Self::BlindHoldout)
    }
}

/// Content-addressed binding to one dataset partition plus its transitive
/// upstream calibration taint IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetBinding {
    /// Stable dataset identifier (e.g. `"cooling-level-c-cal-v1"`).
    pub dataset_id: String,
    /// Declared partition role.
    pub partition: DataPartitionRole,
    /// Number of observations in this bound partition (must be `> 0`).
    pub sample_count: usize,
    /// Non-zero content digest of the exact dataset bytes/manifest.
    pub content_digest: ProvenanceHash,
    /// Transitive dataset IDs consumed by any parent artifact that produced
    /// this dataset (catches transitive laundering: train A on X -> fit B on A -> validate B on X).
    pub parent_taint_ids: Vec<String>,
}

/// A named quantitative metric paired with its physical unit and optional
/// uncertainty half-width (`None` renders explicitly as `"NO-DATA"`).
#[derive(Debug, Clone, PartialEq)]
pub struct MetricWithUncertainty {
    /// Metric identifier (e.g. `"held_out_max_abs_err"`).
    pub name: String,
    /// Finite nominal metric value.
    pub value: f64,
    /// Optional non-negative finite uncertainty half-width (`None` => `NO-DATA`).
    pub half_width: Option<f64>,
    /// Physical unit (`"1"` for dimensionless).
    pub unit: String,
}

/// Explicit uncertainty-calibration disclosure for a learned component.
#[derive(Debug, Clone, PartialEq)]
pub enum CalibrationStatus {
    /// Calibrated via conformal or empirical coverage evidence.
    Calibrated {
        /// Target nominal coverage `1 - alpha` strictly in `(0, 1)`.
        coverage_target: f64,
        /// Observed empirical coverage on the calibration/held-out split in `[0, 1]`.
        empirical_coverage: f64,
        /// Number of calibration samples (`> 0`).
        calibration_samples: usize,
        /// Reference to the retained calibration evidence artifact.
        evidence_ref: String,
    },
    /// Calibration is unstated; visibly admitted only under the strictest
    /// downstream authority cap (`ColorRank::Unverified`).
    Unstated {
        /// Explicit explanation of why calibration evidence is absent.
        reason: String,
    },
}

/// Measured physics-conservation residual check for a learned component.
#[derive(Debug, Clone, PartialEq)]
pub enum PhysicsResidualCheck {
    /// Conservation/PDE residual measured on held-out evaluations.
    Measured {
        /// Named physical invariant (e.g. `"first_law_energy_balance"`).
        invariant: String,
        /// Maximum observed absolute residual (`>= 0.0`, finite).
        max_residual: f64,
        /// Physical unit of the residual.
        unit: String,
        /// Admitted tolerance (`> 0.0`, finite).
        tolerance: f64,
    },
    /// Explicitly not applicable (e.g. a pure retrieval or ranking selector).
    NotApplicable {
        /// Justification explaining why no conservation law applies.
        reason: String,
    },
}

impl PhysicsResidualCheck {
    /// True when the check either passes within tolerance or is explicitly `NotApplicable`.
    #[must_use]
    pub fn passed(&self) -> bool {
        match self {
            Self::Measured {
                max_residual,
                tolerance,
                ..
            } => max_residual.is_finite() && tolerance.is_finite() && *max_residual <= *tolerance,
            Self::NotApplicable { .. } => true,
        }
    }
}

/// Action taken when a query falls outside the component's validity domain or
/// exceeds its conformal/escalation band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OodAction {
    /// Escalate immediately to the named classical certified solver.
    EscalateToCertified,
    /// Refuse to emit a prediction and surface an explicit abstention.
    AbstainAndRefuse,
    /// Fall back to a lower-order physics model with explicit discrepancy band.
    FallbackToCoarseModel,
}

impl OodAction {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EscalateToCertified => "escalate-to-certified",
            Self::AbstainAndRefuse => "abstain-and-refuse",
            Self::FallbackToCoarseModel => "fallback-to-coarse-model",
        }
    }
}

/// Explicit escalation and fallback contract carried by every learned card.
#[derive(Debug, Clone, PartialEq)]
pub struct EscalationPolicy {
    /// Action taken on out-of-domain or wide-band queries.
    pub ood_action: OodAction,
    /// Named classical fallback solver or refusal path (must be non-blank).
    pub fallback_target: String,
    /// Maximum admissible band half-width before escalation (`>= 0.0`, finite).
    pub max_band_half_width: f64,
    /// Mandatory sampled audit fraction in `(0.0, 1.0]` where escalation runs
    /// anyway to prevent silent sufficiency-skip bias (`f85xj.14.3`).
    pub mandatory_audit_fraction: f64,
}

/// Typed completeness classification returned by [`LearnedComponentCard::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardCompleteness {
    /// All required fields present, calibration quantified, and physics check passed.
    CompleteCalibrated,
    /// Valid card with explicitly unstated calibration; caps downstream authority at `Unverified`.
    UnstatedCalibration,
    /// Measured physics residual exceeded tolerance; forces escalation on every query.
    PhysicsResidualFailed,
}

impl CardCompleteness {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompleteCalibrated => "complete-calibrated",
            Self::UnstatedCalibration => "unstated-calibration",
            Self::PhysicsResidualFailed => "physics-residual-failed",
        }
    }
}

/// Structured fail-closed refusal for learned-component card validation,
/// registration, taint checking, and proposer/verifier boundary violations.
#[derive(Debug, Clone, PartialEq)]
pub enum LearnedCardError {
    /// Required text field was empty or whitespace-only.
    BlankField {
        /// Dotted field path.
        field: &'static str,
    },
    /// Required collection field was empty or exceeded [`MAX_CARD_COLLECTION_ITEMS`].
    InvalidCollection {
        /// Dotted field path.
        field: &'static str,
        /// Observed length.
        len: usize,
    },
    /// Numeric field was non-finite or outside its admissible domain.
    InvalidNumeric {
        /// Dotted field path.
        field: &'static str,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Content digest was zero (unattached/unhashed artifact or dataset).
    ZeroDigest {
        /// Dotted field path.
        field: &'static str,
    },
    /// Dataset binding carried an invalid partition role for its section.
    PartitionRoleMismatch {
        /// Dataset identifier.
        dataset_id: String,
        /// Declared partition role.
        role: DataPartitionRole,
        /// Expected section (`"training_datasets"` or `"evaluation_datasets"`).
        section: &'static str,
    },
    /// Direct or transitive overlap between training/calibration data and
    /// validation/blind-holdout data (leakage / taint violation).
    ValidationPartitionTaint {
        /// Overlapping dataset identifier or digest description.
        overlap: String,
        /// Taint provenance path (`direct` or `transitive:<parent>`).
        taint_chain: String,
    },
    /// Attempted to register a card ID already bound to a different digest.
    ConflictingCardRegistration {
        /// Card identifier.
        card_id: String,
    },
    /// Attempted to bind or execute a learned component with no registered card.
    MissingCard {
        /// Component name.
        component: String,
        /// Referenced card ID.
        card_id: String,
    },
    /// Component's runtime artifact digest does not match its registered card.
    ArtifactDetached {
        /// Component name.
        component: String,
        /// Expected digest from the registered card.
        expected: ProvenanceHash,
        /// Observed runtime artifact digest.
        found: ProvenanceHash,
    },
    /// Independent verifier identity was blank or identical to the proposer card.
    InvalidVerifier {
        /// Human-readable diagnosis.
        detail: String,
    },
    /// Warm-start independence check failed: the learned initial guess steered
    /// the solver to a materially different solution than cold start.
    WarmStartDriftRefusal {
        /// Proposal card identifier.
        card_id: String,
        /// Observed difference `|warm - cold|`.
        delta: f64,
        /// Admitted tolerance.
        tolerance: f64,
    },
    /// Independent classical verifier rejected the proposal.
    VerifierRejected {
        /// Verifier identifier.
        verifier_id: String,
        /// Verifier diagnostic.
        reason: String,
    },
    /// Live decisive metrics (`f85xj.14.2`) triggered auto-demotion.
    LiveMetricsDemoted {
        /// Demoted component identifier.
        component: String,
        /// Ordered breach/alarm diagnostics.
        reasons: Vec<String>,
    },
}

impl fmt::Display for LearnedCardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlankField { field } => {
                write!(f, "learned component card requires non-blank `{field}`")
            }
            Self::InvalidCollection { field, len } => write!(
                f,
                "learned component card field `{field}` has invalid length {len} (must be 1..={MAX_CARD_COLLECTION_ITEMS})"
            ),
            Self::InvalidNumeric { field, reason } => {
                write!(f, "learned component card field `{field}` invalid: {reason}")
            }
            Self::ZeroDigest { field } => {
                write!(f, "learned component card field `{field}` must have non-zero content digest")
            }
            Self::PartitionRoleMismatch {
                dataset_id,
                role,
                section,
            } => write!(
                f,
                "dataset `{dataset_id}` has partition `{}` which is forbidden in `{section}`",
                role.as_str()
            ),
            Self::ValidationPartitionTaint {
                overlap,
                taint_chain,
            } => write!(
                f,
                "validation partition taint detected on `{overlap}` via `{taint_chain}`: training/calibration data must remain strictly disjoint from validation/blind-holdout data"
            ),
            Self::ConflictingCardRegistration { card_id } => write!(
                f,
                "learned component card `{card_id}` is already registered with a different canonical digest"
            ),
            Self::MissingCard { component, card_id } => write!(
                f,
                "learned component `{component}` cannot bind: card `{card_id}` is not registered"
            ),
            Self::ArtifactDetached {
                component,
                expected,
                found,
            } => write!(
                f,
                "learned component `{component}` artifact digest {:016x} does not match registered card digest {:016x}",
                found.0, expected.0
            ),
            Self::InvalidVerifier { detail } => write!(f, "invalid independent verifier: {detail}"),
            Self::WarmStartDriftRefusal {
                card_id,
                delta,
                tolerance,
            } => write!(
                f,
                "warm-start independence failed for `{card_id}`: |warm - cold| = {delta:.3e} exceeds tolerance {tolerance:.3e}"
            ),
            Self::VerifierRejected {
                verifier_id,
                reason,
            } => write!(f, "verifier `{verifier_id}` rejected proposal: {reason}"),
            Self::LiveMetricsDemoted { component, reasons } => write!(
                f,
                "learned component `{component}` auto-demoted by live decisive metrics: {}",
                reasons.join("; ")
            ),
        }
    }
}

impl std::error::Error for LearnedCardError {}

/// Mandatory evidence card disclosing everything about one learned artifact
/// (`f85xj.14.1`). A complete card documents evidence and NEVER makes the
/// learned component an authority.
#[derive(Debug, Clone, PartialEq)]
pub struct LearnedComponentCard {
    /// Stable component card identifier (e.g. `"pod-heatsink-thermal-v1"`).
    pub id: String,
    /// Semantic version string.
    pub version: String,
    /// Component category.
    pub kind: LearnedComponentKind,
    /// Explicit intended purpose.
    pub purpose: String,
    /// Architecture / algorithm description (e.g. `"method-of-snapshots-pod-r8"`).
    pub architecture: String,
    /// Data/model license string.
    pub license: String,
    /// Deterministic construction seed.
    pub seed: u64,
    /// Preprocessing pipeline specification (non-blank).
    pub preprocessing: String,
    /// Input feature `(name, unit)` pairs.
    pub input_features: Vec<(String, String)>,
    /// Output target `(name, unit)` pairs.
    pub target_outputs: Vec<(String, String)>,
    /// Explicitly forbidden uses (non-empty).
    pub forbidden_uses: Vec<String>,
    /// Known failure modes (non-empty).
    pub known_failures: Vec<String>,
    /// Exact authorized downstream consumers (non-empty).
    pub consumers: Vec<String>,
    /// Typed parameter/regime validity box.
    pub validity_domain: ValidityDomain,
    /// Training/calibration dataset bindings (strictly `Training` or `Calibration`).
    pub training_datasets: Vec<DatasetBinding>,
    /// Held-out evaluation dataset bindings (strictly `Validation` or `BlindHoldout`).
    pub evaluation_datasets: Vec<DatasetBinding>,
    /// Training/calibration split metrics.
    pub calibration_metrics: Vec<MetricWithUncertainty>,
    /// Held-out evaluation split metrics (non-empty).
    pub held_out_metrics: Vec<MetricWithUncertainty>,
    /// Conformal / coverage calibration status.
    pub calibration: CalibrationStatus,
    /// Measured physics-conservation residual check (or justified `NotApplicable`).
    pub physics_residual: PhysicsResidualCheck,
    /// Optional drift-monitoring channel references (`e12_8`).
    pub drift_channel_refs: Vec<String>,
    /// Mandatory OOD/escalation/fallback policy.
    pub escalation: EscalationPolicy,
    /// Content digest binding this card to the exact trained model weights/basis.
    pub artifact_digest: ProvenanceHash,
}

fn require_non_blank(field: &'static str, s: &str) -> Result<(), LearnedCardError> {
    if s.trim().is_empty() {
        return Err(LearnedCardError::BlankField { field });
    }
    Ok(())
}

fn require_non_empty_strings(field: &'static str, items: &[String]) -> Result<(), LearnedCardError> {
    if items.is_empty() || items.len() > MAX_CARD_COLLECTION_ITEMS {
        return Err(LearnedCardError::InvalidCollection {
            field,
            len: items.len(),
        });
    }
    for s in items {
        require_non_blank(field, s)?;
    }
    Ok(())
}

fn require_name_unit_pairs(
    field: &'static str,
    pairs: &[(String, String)],
) -> Result<(), LearnedCardError> {
    if pairs.is_empty() || pairs.len() > MAX_CARD_COLLECTION_ITEMS {
        return Err(LearnedCardError::InvalidCollection {
            field,
            len: pairs.len(),
        });
    }
    for (name, unit) in pairs {
        require_non_blank(field, name)?;
        require_non_blank(field, unit)?;
    }
    Ok(())
}

fn validate_metrics(
    field: &'static str,
    metrics: &[MetricWithUncertainty],
    allow_empty: bool,
) -> Result<(), LearnedCardError> {
    if (!allow_empty && metrics.is_empty()) || metrics.len() > MAX_CARD_COLLECTION_ITEMS {
        return Err(LearnedCardError::InvalidCollection {
            field,
            len: metrics.len(),
        });
    }
    for m in metrics {
        require_non_blank(field, &m.name)?;
        require_non_blank(field, &m.unit)?;
        if !m.value.is_finite() {
            return Err(LearnedCardError::InvalidNumeric {
                field,
                reason: "metric value must be finite",
            });
        }
        if let Some(hw) = m.half_width
            && (!hw.is_finite() || hw < 0.0)
        {
            return Err(LearnedCardError::InvalidNumeric {
                field,
                reason: "metric half-width must be finite and non-negative",
            });
        }
    }
    Ok(())
}

impl LearnedComponentCard {
    /// Validate every required disclosure field, numeric bound, artifact
    /// binding, and training-vs-evaluation partition disjointness (including
    /// transitive parent taint IDs).
    ///
    /// # Errors
    /// Returns a fail-closed [`LearnedCardError`] on the first violation.
    pub fn validate(&self) -> Result<CardCompleteness, LearnedCardError> {
        require_non_blank("id", &self.id)?;
        require_non_blank("version", &self.version)?;
        require_non_blank("purpose", &self.purpose)?;
        require_non_blank("architecture", &self.architecture)?;
        require_non_blank("license", &self.license)?;
        require_non_blank("preprocessing", &self.preprocessing)?;
        require_name_unit_pairs("input_features", &self.input_features)?;
        require_name_unit_pairs("target_outputs", &self.target_outputs)?;
        require_non_empty_strings("forbidden_uses", &self.forbidden_uses)?;
        require_non_empty_strings("known_failures", &self.known_failures)?;
        require_non_empty_strings("consumers", &self.consumers)?;

        if self.artifact_digest.0 == 0 {
            return Err(LearnedCardError::ZeroDigest {
                field: "artifact_digest",
            });
        }

        if self.training_datasets.is_empty()
            || self.training_datasets.len() > MAX_CARD_COLLECTION_ITEMS
        {
            return Err(LearnedCardError::InvalidCollection {
                field: "training_datasets",
                len: self.training_datasets.len(),
            });
        }
        if self.evaluation_datasets.is_empty()
            || self.evaluation_datasets.len() > MAX_CARD_COLLECTION_ITEMS
        {
            return Err(LearnedCardError::InvalidCollection {
                field: "evaluation_datasets",
                len: self.evaluation_datasets.len(),
            });
        }

        let mut train_ids: BTreeMap<&str, String> = BTreeMap::new();
        let mut train_digests: BTreeMap<ProvenanceHash, String> = BTreeMap::new();

        for ds in &self.training_datasets {
            require_non_blank("training_datasets.dataset_id", &ds.dataset_id)?;
            if ds.sample_count == 0 {
                return Err(LearnedCardError::InvalidNumeric {
                    field: "training_datasets.sample_count",
                    reason: "dataset sample_count must be > 0",
                });
            }
            if ds.content_digest.0 == 0 {
                return Err(LearnedCardError::ZeroDigest {
                    field: "training_datasets.content_digest",
                });
            }
            if !ds.partition.is_training_or_calibration() {
                return Err(LearnedCardError::PartitionRoleMismatch {
                    dataset_id: ds.dataset_id.clone(),
                    role: ds.partition,
                    section: "training_datasets",
                });
            }
            train_ids
                .entry(ds.dataset_id.as_str())
                .or_insert_with(|| format!("direct:{}", ds.dataset_id));
            train_digests
                .entry(ds.content_digest)
                .or_insert_with(|| format!("direct_digest:{}", ds.dataset_id));
            for parent in &ds.parent_taint_ids {
                require_non_blank("training_datasets.parent_taint_ids", parent)?;
                train_ids
                    .entry(parent.as_str())
                    .or_insert_with(|| format!("transitive:{}->{}", ds.dataset_id, parent));
            }
        }

        for ds in &self.evaluation_datasets {
            require_non_blank("evaluation_datasets.dataset_id", &ds.dataset_id)?;
            if ds.sample_count == 0 {
                return Err(LearnedCardError::InvalidNumeric {
                    field: "evaluation_datasets.sample_count",
                    reason: "dataset sample_count must be > 0",
                });
            }
            if ds.content_digest.0 == 0 {
                return Err(LearnedCardError::ZeroDigest {
                    field: "evaluation_datasets.content_digest",
                });
            }
            if !ds.partition.is_evaluation_holdout() {
                return Err(LearnedCardError::PartitionRoleMismatch {
                    dataset_id: ds.dataset_id.clone(),
                    role: ds.partition,
                    section: "evaluation_datasets",
                });
            }
            if let Some(chain) = train_ids.get(ds.dataset_id.as_str()) {
                return Err(LearnedCardError::ValidationPartitionTaint {
                    overlap: ds.dataset_id.clone(),
                    taint_chain: chain.clone(),
                });
            }
            if let Some(chain) = train_digests.get(&ds.content_digest) {
                return Err(LearnedCardError::ValidationPartitionTaint {
                    overlap: format!("{} ({:016x})", ds.dataset_id, ds.content_digest.0),
                    taint_chain: chain.clone(),
                });
            }
        }

        validate_metrics("calibration_metrics", &self.calibration_metrics, true)?;
        validate_metrics("held_out_metrics", &self.held_out_metrics, false)?;

        let calibrated = match &self.calibration {
            CalibrationStatus::Calibrated {
                coverage_target,
                empirical_coverage,
                calibration_samples,
                evidence_ref,
            } => {
                if !coverage_target.is_finite()
                    || *coverage_target <= 0.0
                    || *coverage_target >= 1.0
                {
                    return Err(LearnedCardError::InvalidNumeric {
                        field: "calibration.coverage_target",
                        reason: "coverage_target must be finite in (0, 1)",
                    });
                }
                if !empirical_coverage.is_finite()
                    || *empirical_coverage < 0.0
                    || *empirical_coverage > 1.0
                {
                    return Err(LearnedCardError::InvalidNumeric {
                        field: "calibration.empirical_coverage",
                        reason: "empirical_coverage must be finite in [0, 1]",
                    });
                }
                if *calibration_samples == 0 {
                    return Err(LearnedCardError::InvalidNumeric {
                        field: "calibration.calibration_samples",
                        reason: "calibration_samples must be > 0",
                    });
                }
                require_non_blank("calibration.evidence_ref", evidence_ref)?;
                true
            }
            CalibrationStatus::Unstated { reason } => {
                require_non_blank("calibration.reason", reason)?;
                false
            }
        };

        let physics_ok = match &self.physics_residual {
            PhysicsResidualCheck::Measured {
                invariant,
                max_residual,
                unit,
                tolerance,
            } => {
                require_non_blank("physics_residual.invariant", invariant)?;
                require_non_blank("physics_residual.unit", unit)?;
                if !max_residual.is_finite() || *max_residual < 0.0 {
                    return Err(LearnedCardError::InvalidNumeric {
                        field: "physics_residual.max_residual",
                        reason: "max_residual must be finite and non-negative",
                    });
                }
                if !tolerance.is_finite() || *tolerance <= 0.0 {
                    return Err(LearnedCardError::InvalidNumeric {
                        field: "physics_residual.tolerance",
                        reason: "tolerance must be finite and positive",
                    });
                }
                *max_residual <= *tolerance
            }
            PhysicsResidualCheck::NotApplicable { reason } => {
                require_non_blank("physics_residual.reason", reason)?;
                true
            }
        };

        for ch in &self.drift_channel_refs {
            require_non_blank("drift_channel_refs", ch)?;
        }
        if self.drift_channel_refs.len() > MAX_CARD_COLLECTION_ITEMS {
            return Err(LearnedCardError::InvalidCollection {
                field: "drift_channel_refs",
                len: self.drift_channel_refs.len(),
            });
        }

        require_non_blank("escalation.fallback_target", &self.escalation.fallback_target)?;
        if !self.escalation.max_band_half_width.is_finite()
            || self.escalation.max_band_half_width < 0.0
        {
            return Err(LearnedCardError::InvalidNumeric {
                field: "escalation.max_band_half_width",
                reason: "max_band_half_width must be finite and non-negative",
            });
        }
        if !self.escalation.mandatory_audit_fraction.is_finite()
            || self.escalation.mandatory_audit_fraction <= 0.0
            || self.escalation.mandatory_audit_fraction > 1.0
        {
            return Err(LearnedCardError::InvalidNumeric {
                field: "escalation.mandatory_audit_fraction",
                reason: "mandatory_audit_fraction must be finite in (0, 1]",
            });
        }

        if !physics_ok {
            Ok(CardCompleteness::PhysicsResidualFailed)
        } else if calibrated {
            Ok(CardCompleteness::CompleteCalibrated)
        } else {
            Ok(CardCompleteness::UnstatedCalibration)
        }
    }

    /// Collect all direct and transitive dataset IDs and content digests that
    /// taint this component.
    #[must_use]
    pub fn taint_closure(&self) -> (BTreeSet<String>, BTreeSet<ProvenanceHash>) {
        let mut ids = BTreeSet::new();
        let mut digests = BTreeSet::new();
        for ds in &self.training_datasets {
            ids.insert(ds.dataset_id.clone());
            digests.insert(ds.content_digest);
            for p in &ds.parent_taint_ids {
                ids.insert(p.clone());
            }
        }
        (ids, digests)
    }

    /// Maximum epistemic authority rank a learned component may ever propose.
    ///
    /// **Structural invariant (`f85xj.14.1` / `f85xj.14.3`):** a learned card
    /// NEVER mints `ColorRank::Verified` or `ColorRank::Validated` authority;
    /// at most `Some(ColorRank::Estimated)` when calibrated and
    /// physics-consistent, and `None` (`NoClaim`) when calibration is unstated
    /// or the measured physics residual fails.
    #[must_use]
    pub fn authority_ceiling(&self, completeness: CardCompleteness) -> Option<ColorRank> {
        match completeness {
            CardCompleteness::CompleteCalibrated => Some(ColorRank::Estimated),
            CardCompleteness::UnstatedCalibration | CardCompleteness::PhysicsResidualFailed => None,
        }
    }

    /// Project this learned card onto an [`fs_evidence::ModelCard`] so
    /// downstream evidence registries record its assumptions, failures,
    /// validity domain, and canonical provenance.
    ///
    /// # Errors
    /// Returns [`LearnedCardError`] if validation fails.
    pub fn to_model_card(&self) -> Result<ModelCard, LearnedCardError> {
        let completeness = self.validate()?;
        let mut assumptions = vec![
            format!("learned-kind={}", self.kind.as_str()),
            format!("completeness={}", completeness.as_str()),
            format!("preprocessing={}", self.preprocessing),
            format!("ood-action={}", self.escalation.ood_action.as_str()),
            format!("fallback-target={}", self.escalation.fallback_target),
            format!(
                "mandatory-audit-fraction={:.6}",
                self.escalation.mandatory_audit_fraction
            ),
        ];
        assumptions.extend(
            self.forbidden_uses
                .iter()
                .map(|u| format!("forbidden-use:{u}")),
        );
        let discrepancy_rel = self.escalation.max_band_half_width.max(0.0);
        let card = ModelCard::new(
            self.id.clone(),
            self.version.clone(),
            Ambition::Frontier,
            assumptions,
            self.validity_domain.clone(),
            self.known_failures.clone(),
            discrepancy_rel,
        )
        .with_calibration(self.canonical_digest());
        Ok(card)
    }

    /// Canonical, permutation-invariant JSON representation. Reordering
    /// set-valued slices (`forbidden_uses`, `known_failures`, `consumers`,
    /// `training_datasets`, `evaluation_datasets`, `input_features`,
    /// `target_outputs`, metrics, `drift_channel_refs`) yields byte-identical JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut forbidden = self.forbidden_uses.clone();
        forbidden.sort();
        forbidden.dedup();
        let mut failures = self.known_failures.clone();
        failures.sort();
        failures.dedup();
        let mut consumers = self.consumers.clone();
        consumers.sort();
        consumers.dedup();
        let mut drift = self.drift_channel_refs.clone();
        drift.sort();
        drift.dedup();
        let mut features = self.input_features.clone();
        features.sort();
        let mut targets = self.target_outputs.clone();
        targets.sort();

        let mut train = self.training_datasets.clone();
        for d in &mut train {
            d.parent_taint_ids.sort();
            d.parent_taint_ids.dedup();
        }
        train.sort_by(|a, b| {
            a.dataset_id
                .cmp(&b.dataset_id)
                .then(a.content_digest.cmp(&b.content_digest))
        });

        let mut eval = self.evaluation_datasets.clone();
        for d in &mut eval {
            d.parent_taint_ids.sort();
            d.parent_taint_ids.dedup();
        }
        eval.sort_by(|a, b| {
            a.dataset_id
                .cmp(&b.dataset_id)
                .then(a.content_digest.cmp(&b.content_digest))
        });

        let mut cal_m = self.calibration_metrics.clone();
        cal_m.sort_by(|a, b| a.name.cmp(&b.name).then(a.unit.cmp(&b.unit)));
        let mut eval_m = self.held_out_metrics.clone();
        eval_m.sort_by(|a, b| a.name.cmp(&b.name).then(a.unit.cmp(&b.unit)));

        let mut s = String::with_capacity(1024);
        let _ = write!(
            s,
            "{{\"schema\":\"frankensim.surrogate.learned-component-card.v1\",\
             \"id\":{},\"version\":{},\"kind\":{},\"purpose\":{},\"architecture\":{},\
             \"license\":{},\"seed\":{},\"preprocessing\":{},\"artifact_digest\":\"{:016x}\",",
            json_str(&self.id),
            json_str(&self.version),
            json_str(self.kind.as_str()),
            json_str(&self.purpose),
            json_str(&self.architecture),
            json_str(&self.license),
            self.seed,
            json_str(&self.preprocessing),
            self.artifact_digest.0,
        );
        s.push_str("\"input_features\":");
        write_pairs_json(&mut s, &features);
        s.push_str(",\"target_outputs\":");
        write_pairs_json(&mut s, &targets);
        s.push_str(",\"forbidden_uses\":");
        write_strs_json(&mut s, &forbidden);
        s.push_str(",\"known_failures\":");
        write_strs_json(&mut s, &failures);
        s.push_str(",\"consumers\":");
        write_strs_json(&mut s, &consumers);
        s.push_str(",\"validity_domain\":");
        write_validity_domain_json(&mut s, &self.validity_domain);
        s.push_str(",\"training_datasets\":");
        write_datasets_json(&mut s, &train);
        s.push_str(",\"evaluation_datasets\":");
        write_datasets_json(&mut s, &eval);
        s.push_str(",\"calibration_metrics\":");
        write_metrics_json(&mut s, &cal_m);
        s.push_str(",\"held_out_metrics\":");
        write_metrics_json(&mut s, &eval_m);
        s.push_str(",\"calibration\":");
        match &self.calibration {
            CalibrationStatus::Calibrated {
                coverage_target,
                empirical_coverage,
                calibration_samples,
                evidence_ref,
            } => {
                let _ = write!(
                    s,
                    "{{\"status\":\"calibrated\",\"coverage_target\":{},\"empirical_coverage\":{},\"calibration_samples\":{},\"evidence_ref\":{}}}",
                    fmt_num(*coverage_target),
                    fmt_num(*empirical_coverage),
                    calibration_samples,
                    json_str(evidence_ref),
                );
            }
            CalibrationStatus::Unstated { reason } => {
                let _ = write!(
                    s,
                    "{{\"status\":\"unstated\",\"reason\":{}}}",
                    json_str(reason)
                );
            }
        }
        s.push_str(",\"physics_residual\":");
        match &self.physics_residual {
            PhysicsResidualCheck::Measured {
                invariant,
                max_residual,
                unit,
                tolerance,
            } => {
                let _ = write!(
                    s,
                    "{{\"status\":\"measured\",\"invariant\":{},\"max_residual\":{},\"unit\":{},\"tolerance\":{},\"passed\":{}}}",
                    json_str(invariant),
                    fmt_num(*max_residual),
                    json_str(unit),
                    fmt_num(*tolerance),
                    *max_residual <= *tolerance,
                );
            }
            PhysicsResidualCheck::NotApplicable { reason } => {
                let _ = write!(
                    s,
                    "{{\"status\":\"not-applicable\",\"reason\":{}}}",
                    json_str(reason)
                );
            }
        }
        s.push_str(",\"drift_channel_refs\":");
        write_strs_json(&mut s, &drift);
        let _ = write!(
            s,
            ",\"escalation\":{{\"ood_action\":{},\"fallback_target\":{},\"max_band_half_width\":{},\"mandatory_audit_fraction\":{}}}}}",
            json_str(self.escalation.ood_action.as_str()),
            json_str(&self.escalation.fallback_target),
            fmt_num(self.escalation.max_band_half_width),
            fmt_num(self.escalation.mandatory_audit_fraction),
        );
        s
    }

    /// Deterministic content digest over the canonical JSON encoding.
    #[must_use]
    pub fn canonical_digest(&self) -> ProvenanceHash {
        ProvenanceHash::of_bytes(self.to_canonical_json().as_bytes())
    }
}

/// Summary row emitted by [`LearnedComponentRegistry::audit_rows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearnedComponentAuditRow {
    /// Bound runtime component name.
    pub component: String,
    /// Governing card identifier.
    pub card_id: String,
    /// Learned component kind.
    pub kind: LearnedComponentKind,
    /// Validated completeness level.
    pub completeness: CardCompleteness,
    /// Permanent authority ceiling (`None` = `NoClaim`, or at most `Some(ColorRank::Estimated)`).
    pub authority_ceiling: Option<ColorRank>,
    /// Named fallback solver/path.
    pub fallback_target: String,
    /// Canonical digest of the governing card.
    pub card_digest: ProvenanceHash,
}

/// Registration gate enforcing "no card, no learned component", artifact digest
/// binding, and validation-partition taint checks (`f85xj.14.1`).
#[derive(Debug, Default, Clone)]
pub struct LearnedComponentRegistry {
    cards: BTreeMap<String, (LearnedComponentCard, CardCompleteness, ProvenanceHash)>,
    bindings: BTreeMap<String, String>,
}

impl LearnedComponentRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate and register a [`LearnedComponentCard`]. Re-registering the
    /// exact same canonical digest is idempotent; conflicting digests refuse.
    ///
    /// # Errors
    /// Returns [`LearnedCardError`] on validation failure or digest conflict.
    pub fn register_card(
        &mut self,
        card: LearnedComponentCard,
    ) -> Result<CardCompleteness, LearnedCardError> {
        let completeness = card.validate()?;
        let digest = card.canonical_digest();
        if let Some((_, _, existing_digest)) = self.cards.get(&card.id) {
            if *existing_digest != digest {
                return Err(LearnedCardError::ConflictingCardRegistration {
                    card_id: card.id.clone(),
                });
            }
            return Ok(completeness);
        }
        self.cards.insert(card.id.clone(), (card, completeness, digest));
        Ok(completeness)
    }

    /// Bind a learned component to its registered card, verifying exact
    /// `artifact_digest` match so a card can never be detached from its weights.
    ///
    /// # Errors
    /// Returns [`LearnedCardError::MissingCard`] or [`LearnedCardError::ArtifactDetached`].
    pub fn bind_component(
        &mut self,
        component: impl Into<String>,
        card_id: impl Into<String>,
        artifact_digest: ProvenanceHash,
    ) -> Result<&LearnedComponentCard, LearnedCardError> {
        let component = component.into();
        let card_id = card_id.into();
        let Some((card, _, _)) = self.cards.get(&card_id) else {
            return Err(LearnedCardError::MissingCard { component, card_id });
        };
        if card.artifact_digest != artifact_digest {
            return Err(LearnedCardError::ArtifactDetached {
                component,
                expected: card.artifact_digest,
                found: artifact_digest,
            });
        }
        self.bindings.insert(component, card_id.clone());
        Ok(&self.cards[&card_id].0)
    }

    /// Check whether evaluating a bound component on the given validation
    /// dataset IDs/digests would violate direct or transitive taint isolation.
    ///
    /// # Errors
    /// Returns [`LearnedCardError::MissingCard`] or [`LearnedCardError::ValidationPartitionTaint`].
    pub fn check_evaluation_taint(
        &self,
        component: &str,
        validation_dataset_ids: &[&str],
        validation_digests: &[ProvenanceHash],
    ) -> Result<(), LearnedCardError> {
        let Some(card_id) = self.bindings.get(component) else {
            return Err(LearnedCardError::MissingCard {
                component: component.to_string(),
                card_id: "<unbound>".to_string(),
            });
        };
        let (card, _, _) = &self.cards[card_id];
        let (taint_ids, taint_digests) = card.taint_closure();
        for &vid in validation_dataset_ids {
            if taint_ids.contains(vid) {
                return Err(LearnedCardError::ValidationPartitionTaint {
                    overlap: vid.to_string(),
                    taint_chain: format!("component:{component}->card:{card_id}"),
                });
            }
        }
        for &vd in validation_digests {
            if taint_digests.contains(&vd) {
                return Err(LearnedCardError::ValidationPartitionTaint {
                    overlap: format!("{:016x}", vd.0),
                    taint_chain: format!("component:{component}->card:{card_id}:digest"),
                });
            }
        }
        Ok(())
    }

    /// Look up a bound component's card and completeness.
    #[must_use]
    pub fn card_for_component(
        &self,
        component: &str,
    ) -> Option<(&LearnedComponentCard, CardCompleteness)> {
        let card_id = self.bindings.get(component)?;
        let (card, completeness, _) = self.cards.get(card_id)?;
        Some((card, *completeness))
    }

    /// Enforce live decisive-metrics standing (`f85xj.14.2`) at the
    /// registration gate so auto-demoted components cannot stay active on stale
    /// training-time card metrics alone.
    ///
    /// # Errors
    /// Refuses with [`LearnedCardError::MissingCard`] if unbound or
    /// [`LearnedCardError::LiveMetricsDemoted`] if `report.auto_demoted` or
    /// `report.false_safe_alarm` is set.
    pub fn check_live_standing(
        &self,
        component: &str,
        report: &crate::metrics::DecisiveMetricsReport,
    ) -> Result<(), LearnedCardError> {
        if !self.bindings.contains_key(component) {
            return Err(LearnedCardError::MissingCard {
                component: component.to_string(),
                card_id: "<unbound>".to_string(),
            });
        }
        if report.component_id != component {
            return Err(LearnedCardError::InvalidVerifier {
                detail: format!(
                    "metrics report is for `{}` rather than `{component}`",
                    report.component_id
                ),
            });
        }
        if report.auto_demoted || report.false_safe_alarm {
            return Err(LearnedCardError::LiveMetricsDemoted {
                component: component.to_string(),
                reasons: report.demotion_reasons.clone(),
            });
        }
        Ok(())
    }

    /// Deterministic sorted audit table across all registered learned components.
    #[must_use]
    pub fn audit_rows(&self) -> Vec<LearnedComponentAuditRow> {
        self.bindings
            .iter()
            .filter_map(|(component, card_id)| {
                let (card, completeness, digest) = self.cards.get(card_id)?;
                Some(LearnedComponentAuditRow {
                    component: component.clone(),
                    card_id: card.id.clone(),
                    kind: card.kind,
                    completeness: *completeness,
                    authority_ceiling: card.authority_ceiling(*completeness),
                    fallback_target: card.escalation.fallback_target.clone(),
                    card_digest: *digest,
                })
            })
            .collect()
    }
}

/// Influence channel by which a learned artifact interacts with a solver or
/// planner (`f85xj.14.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InfluenceChannel {
    /// Initial guess feeding a start-independent classical solver.
    WarmStart,
    /// Mesh adaptation/refinement proposal audited by an independent estimator.
    MeshProposal,
    /// Algorithm/preconditioner selection heuristic.
    SelectorPolicy,
    /// Fidelity-sufficiency skip prediction (always subject to sampled audit).
    SufficiencySkip,
    /// Direct response-surface surrogate prediction under conformal bands.
    SurrogatePrediction,
}

impl InfluenceChannel {
    /// Stable lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WarmStart => "warm-start",
            Self::MeshProposal => "mesh-proposal",
            Self::SelectorPolicy => "selector-policy",
            Self::SufficiencySkip => "sufficiency-skip",
            Self::SurrogatePrediction => "surrogate-prediction",
        }
    }
}

/// Type-level proposer wrapper (`f85xj.14.3`): learned outputs travel ONLY
/// inside `Proposal<T>`, permanently capped at `<= ColorRank::Estimated`.
///
/// `Proposal<T>` deliberately exposes NO conversion to `Verified` or
/// `Validated` authority. Consuming a proposal for an authoritative decision
/// requires passing it through [`verify_proposal`] or
/// [`verify_warm_start_independence`].
#[derive(Debug, Clone, PartialEq)]
pub struct Proposal<T> {
    candidate: T,
    card_id: String,
    card_digest: ProvenanceHash,
    channel: InfluenceChannel,
    learned_score: f64,
    completeness: CardCompleteness,
    authority_ceiling: Option<ColorRank>,
    mandatory_audit_fraction: f64,
}

impl<T> Proposal<T> {
    /// Read the proposed candidate value (for inspection or passing to an
    /// independent classical verifier).
    #[must_use]
    pub const fn candidate(&self) -> &T {
        &self.candidate
    }

    /// Governing card identifier.
    #[must_use]
    pub fn card_id(&self) -> &str {
        &self.card_id
    }

    /// Canonical digest of the governing card.
    #[must_use]
    pub const fn card_digest(&self) -> ProvenanceHash {
        self.card_digest
    }

    /// Influence channel through which this proposal enters the workflow.
    #[must_use]
    pub const fn channel(&self) -> InfluenceChannel {
        self.channel
    }

    /// Raw learned confidence/score — strictly informational and NEVER passed
    /// into authority decisions.
    #[must_use]
    pub const fn learned_score(&self) -> f64 {
        self.learned_score
    }

    /// Governing card completeness classification.
    #[must_use]
    pub const fn completeness(&self) -> CardCompleteness {
        self.completeness
    }

    /// Permanent authority ceiling (`None` = `NoClaim`, or at most `Some(ColorRank::Estimated)`).
    #[must_use]
    pub const fn authority_ceiling(&self) -> Option<ColorRank> {
        self.authority_ceiling
    }

    /// Mandatory sampled audit fraction carried from the card's escalation policy.
    #[must_use]
    pub const fn mandatory_audit_fraction(&self) -> f64 {
        self.mandatory_audit_fraction
    }
}

/// Sealed receipt proving an independent classical verifier evaluated a
/// [`Proposal<T>`] without consulting its learned score (`f85xj.14.3`).
#[derive(Debug, Clone, PartialEq)]
pub struct VerifierReceipt<V> {
    /// Verified value produced solely by the independent classical verifier.
    pub verified_value: V,
    /// Independent verifier identifier (distinct from the proposer card).
    pub verifier_id: String,
    /// Originating proposal card identifier (provenance link only).
    pub proposal_card_id: String,
    /// Originating proposal card digest.
    pub proposal_card_digest: ProvenanceHash,
    /// Influence channel audited.
    pub channel: InfluenceChannel,
    /// True when a mandatory sampled audit or physics-residual failure forced
    /// full classical verification regardless of the proposer's skip suggestion.
    pub forced_audit_executed: bool,
    /// True when warm-start independence against cold start was verified.
    pub cold_start_verified: bool,
}

/// Independently verify a [`Proposal<T>`] using a classical verifier closure
/// `verifier(&T) -> Result<V, String>`.
///
/// Structural authority guarantee: `verifier` receives ONLY `&T` — never
/// `learned_score` — so the verified output and acceptance decision are
/// mathematically invariant under arbitrary changes to the learned score.
///
/// `audit_draw` is a deterministic uniform draw in `[0, 1)`; when
/// `audit_draw < proposal.mandatory_audit_fraction()` or the card failed its
/// physics-residual check, `forced_audit_executed` is marked `true`.
///
/// # Errors
/// Returns [`LearnedCardError::InvalidVerifier`] or [`LearnedCardError::VerifierRejected`].
pub fn verify_proposal<T, V, F>(
    proposal: &Proposal<T>,
    verifier_id: impl Into<String>,
    audit_draw: f64,
    verifier: F,
) -> Result<VerifierReceipt<V>, LearnedCardError>
where
    F: FnOnce(&T) -> Result<V, String>,
{
    let verifier_id = verifier_id.into();
    if verifier_id.trim().is_empty() {
        return Err(LearnedCardError::InvalidVerifier {
            detail: "verifier_id must be non-blank".into(),
        });
    }
    if verifier_id == proposal.card_id {
        return Err(LearnedCardError::InvalidVerifier {
            detail: format!(
                "proposer `{}` cannot self-verify its own proposal",
                proposal.card_id
            ),
        });
    }
    if !audit_draw.is_finite() || !(0.0..1.0).contains(&audit_draw) {
        return Err(LearnedCardError::InvalidNumeric {
            field: "audit_draw",
            reason: "audit_draw must be finite in [0, 1)",
        });
    }
    let forced_audit_executed = proposal.completeness == CardCompleteness::PhysicsResidualFailed
        || audit_draw < proposal.mandatory_audit_fraction;
    let verified_value = verifier(&proposal.candidate).map_err(|reason| {
        LearnedCardError::VerifierRejected {
            verifier_id: verifier_id.clone(),
            reason,
        }
    })?;
    Ok(VerifierReceipt {
        verified_value,
        verifier_id,
        proposal_card_id: proposal.card_id.clone(),
        proposal_card_digest: proposal.card_digest,
        channel: proposal.channel,
        forced_audit_executed,
        cold_start_verified: false,
    })
}

/// Warm-start independence drill (`f85xj.14.3`): run the independent solver
/// from BOTH the learned warm-start [`Proposal<T>`] and a classical cold start
/// `cold_init`, asserting `|warm - cold| <= independence_tol`.
///
/// # Errors
/// Refuses with [`LearnedCardError::WarmStartDriftRefusal`] if the learned
/// warm start steered the solver away from the cold-start solution.
pub fn verify_warm_start_independence<T, F>(
    proposal: &Proposal<T>,
    verifier_id: impl Into<String>,
    cold_init: &T,
    independence_tol: f64,
    mut solve: F,
) -> Result<VerifierReceipt<f64>, LearnedCardError>
where
    F: FnMut(&T) -> Result<f64, String>,
{
    if !independence_tol.is_finite() || independence_tol < 0.0 {
        return Err(LearnedCardError::InvalidNumeric {
            field: "independence_tol",
            reason: "independence_tol must be finite and non-negative",
        });
    }
    let verifier_id = verifier_id.into();
    if verifier_id.trim().is_empty() || verifier_id == proposal.card_id {
        return Err(LearnedCardError::InvalidVerifier {
            detail: "warm-start verifier must be non-blank and distinct from proposer".into(),
        });
    }
    let warm_val = solve(&proposal.candidate).map_err(|reason| {
        LearnedCardError::VerifierRejected {
            verifier_id: verifier_id.clone(),
            reason,
        }
    })?;
    let cold_val = solve(cold_init).map_err(|reason| LearnedCardError::VerifierRejected {
        verifier_id: verifier_id.clone(),
        reason,
    })?;
    if !warm_val.is_finite() || !cold_val.is_finite() {
        return Err(LearnedCardError::VerifierRejected {
            verifier_id,
            reason: "solver returned non-finite scalar during warm/cold comparison".into(),
        });
    }
    let delta = (warm_val - cold_val).abs();
    if delta > independence_tol {
        return Err(LearnedCardError::WarmStartDriftRefusal {
            card_id: proposal.card_id.clone(),
            delta,
            tolerance: independence_tol,
        });
    }
    Ok(VerifierReceipt {
        verified_value: warm_val,
        verifier_id,
        proposal_card_id: proposal.card_id.clone(),
        proposal_card_digest: proposal.card_digest,
        channel: proposal.channel,
        forced_audit_executed: true,
        cold_start_verified: true,
    })
}

/// Composable wrapper binding ANY existing `fs-surrogate` model (`Pod`, `Dmd`,
/// `Edmd`, `GalerkinDeimRom`, `ChebSpectralOperator1d`, etc.) to a validated
/// [`LearnedComponentCard`] so every emitted output is wrapped in a
/// [`Proposal<T>`].
#[derive(Debug, Clone, PartialEq)]
pub struct GovernedSurrogate<M> {
    model: M,
    card: LearnedComponentCard,
    completeness: CardCompleteness,
    card_digest: ProvenanceHash,
}

impl<M> GovernedSurrogate<M> {
    /// Attach a [`LearnedComponentCard`] to `model`, validating the card before
    /// construction succeeds.
    ///
    /// # Errors
    /// Returns [`LearnedCardError`] if the card is invalid or tainted.
    pub fn try_attach(model: M, card: LearnedComponentCard) -> Result<Self, LearnedCardError> {
        let completeness = card.validate()?;
        let card_digest = card.canonical_digest();
        Ok(Self {
            model,
            card,
            completeness,
            card_digest,
        })
    }

    /// Borrow the underlying surrogate model.
    #[must_use]
    pub const fn model(&self) -> &M {
        &self.model
    }

    /// Borrow the governing card.
    #[must_use]
    pub const fn card(&self) -> &LearnedComponentCard {
        &self.card
    }

    /// Validated completeness status.
    #[must_use]
    pub const fn completeness(&self) -> CardCompleteness {
        self.completeness
    }

    /// Emit a candidate computed from the underlying model inside a sealed
    /// [`Proposal<T>`] capped at `<= ColorRank::Estimated`.
    #[must_use]
    pub fn propose<T>(
        &self,
        channel: InfluenceChannel,
        learned_score: f64,
        compute: impl FnOnce(&M) -> T,
    ) -> Proposal<T> {
        let candidate = compute(&self.model);
        Proposal {
            candidate,
            card_id: self.card.id.clone(),
            card_digest: self.card_digest,
            channel,
            learned_score,
            completeness: self.completeness,
            authority_ceiling: self.card.authority_ceiling(self.completeness),
            mandatory_audit_fraction: self.card.escalation.mandatory_audit_fraction,
        }
    }
}

fn fmt_num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.17e}")
    } else {
        "\"NO-DATA\"".to_string()
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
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
    out
}

fn write_strs_json(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_str(item));
    }
    out.push(']');
}

fn write_pairs_json(out: &mut String, pairs: &[(String, String)]) {
    out.push('[');
    for (i, (name, unit)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":{},\"unit\":{}}}",
            json_str(name),
            json_str(unit)
        );
    }
    out.push(']');
}

fn write_datasets_json(out: &mut String, datasets: &[DatasetBinding]) {
    out.push('[');
    for (i, ds) in datasets.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"dataset_id\":{},\"partition\":{},\"sample_count\":{},\"content_digest\":\"{:016x}\",\"parent_taint_ids\":",
            json_str(&ds.dataset_id),
            json_str(ds.partition.as_str()),
            ds.sample_count,
            ds.content_digest.0,
        );
        write_strs_json(out, &ds.parent_taint_ids);
        out.push('}');
    }
    out.push(']');
}

fn write_validity_domain_json(out: &mut String, domain: &ValidityDomain) {
    out.push('{');
    for (i, (axis, &(lo, hi))) in domain.bounds().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}:[{},{}]", json_str(axis), fmt_num(lo), fmt_num(hi));
    }
    out.push('}');
}

fn write_metrics_json(out: &mut String, metrics: &[MetricWithUncertainty]) {
    out.push('[');
    for (i, m) in metrics.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let hw = m
            .half_width
            .map_or_else(|| "\"NO-DATA\"".to_string(), fmt_num);
        let _ = write!(
            out,
            "{{\"name\":{},\"value\":{},\"half_width\":{},\"unit\":{}}}",
            json_str(&m.name),
            fmt_num(m.value),
            hw,
            json_str(&m.unit),
        );
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pod;

    fn sample_valid_card() -> LearnedComponentCard {
        LearnedComponentCard {
            id: "pod-heatsink-thermal-v1".into(),
            version: "1.0.0".into(),
            kind: LearnedComponentKind::ReducedOrderModel,
            purpose: "Fast thermal field approximation for heatsink parameter screening".into(),
            architecture: "method-of-snapshots-pod-rank-4".into(),
            license: "Apache-2.0".into(),
            seed: 42,
            preprocessing: "mean-centered-si-kelvin".into(),
            input_features: vec![
                ("power_w".into(), "W".into()),
                ("air_vel".into(), "m/s".into()),
            ],
            target_outputs: vec![("t_junction".into(), "K".into())],
            forbidden_uses: vec![
                "safety-certification-without-fem".into(),
                "extrapolation-beyond-re-bounds".into(),
            ],
            known_failures: vec![
                "misses-separated-wake-vortex-shedding".into(),
                "degrades-under-phase-change".into(),
            ],
            consumers: vec!["fs-cli::study".into(), "fs-plan::screening".into()],
            validity_domain: ValidityDomain::unconstrained()
                .with("power_w", 5.0, 45.0)
                .with("air_vel", 0.5, 6.0),
            training_datasets: vec![
                DatasetBinding {
                    dataset_id: "cooling-train-v1".into(),
                    partition: DataPartitionRole::Training,
                    sample_count: 120,
                    content_digest: ProvenanceHash::of_bytes(b"cooling-train-v1-bytes"),
                    parent_taint_ids: vec!["upstream-cal-seed-v0".into()],
                },
                DatasetBinding {
                    dataset_id: "cooling-cal-v1".into(),
                    partition: DataPartitionRole::Calibration,
                    sample_count: 40,
                    content_digest: ProvenanceHash::of_bytes(b"cooling-cal-v1-bytes"),
                    parent_taint_ids: Vec::new(),
                },
            ],
            evaluation_datasets: vec![DatasetBinding {
                dataset_id: "cooling-val-v1".into(),
                partition: DataPartitionRole::Validation,
                sample_count: 30,
                content_digest: ProvenanceHash::of_bytes(b"cooling-val-v1-bytes"),
                parent_taint_ids: Vec::new(),
            }],
            calibration_metrics: vec![MetricWithUncertainty {
                name: "conformal_q90".into(),
                value: 0.42,
                half_width: Some(0.05),
                unit: "K".into(),
            }],
            held_out_metrics: vec![MetricWithUncertainty {
                name: "held_out_max_abs_err".into(),
                value: 0.38,
                half_width: Some(0.06),
                unit: "K".into(),
            }],
            calibration: CalibrationStatus::Calibrated {
                coverage_target: 0.90,
                empirical_coverage: 0.933,
                calibration_samples: 40,
                evidence_ref: "ledger:conformal-cal-001".into(),
            },
            physics_residual: PhysicsResidualCheck::Measured {
                invariant: "first_law_energy_balance".into(),
                max_residual: 1.5e-4,
                unit: "W".into(),
                tolerance: 1.0e-3,
            },
            drift_channel_refs: vec!["drift:cooling-inlet-temp".into()],
            escalation: EscalationPolicy {
                ood_action: OodAction::EscalateToCertified,
                fallback_target: "fs-conduction::steady_fem".into(),
                max_band_half_width: 0.75,
                mandatory_audit_fraction: 0.10,
            },
            artifact_digest: ProvenanceHash::of_bytes(b"pod-basis-weights-v1"),
        }
    }

    #[test]
    fn valid_card_validates_registers_and_never_mints_verified_authority() {
        let card = sample_valid_card();
        let completeness = card.validate().expect("valid card");
        assert_eq!(completeness, CardCompleteness::CompleteCalibrated);
        assert_eq!(
            card.authority_ceiling(completeness),
            Some(ColorRank::Estimated)
        );

        let model_card = card.to_model_card().expect("convert to ModelCard");
        assert_eq!(model_card.name, "pod-heatsink-thermal-v1");
        assert!(model_card.calibration.is_some());

        let mut reg = LearnedComponentRegistry::new();
        reg.register_card(card.clone()).expect("register card");
        reg.bind_component("heatsink_pod", &card.id, card.artifact_digest)
            .expect("bind component");
        reg.check_evaluation_taint(
            "heatsink_pod",
            &["cooling-val-v1"],
            &[ProvenanceHash::of_bytes(b"cooling-val-v1-bytes")],
        )
        .expect("disjoint validation split allowed");

        let rows = reg.audit_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].authority_ceiling, Some(ColorRank::Estimated));
        assert_eq!(rows[0].fallback_target, "fs-conduction::steady_fem");
    }

    #[test]
    fn permutation_invariance_and_mutant_sensitivity_of_canonical_digest() {
        let card_a = sample_valid_card();
        let mut card_b = sample_valid_card();
        card_b.forbidden_uses.reverse();
        card_b.known_failures.reverse();
        card_b.consumers.reverse();
        card_b.input_features.reverse();
        card_b.training_datasets.reverse();

        assert_eq!(card_a.to_canonical_json(), card_b.to_canonical_json());
        assert_eq!(card_a.canonical_digest(), card_b.canonical_digest());

        // Mutant: changing preprocessing or corpus digest MUST move the canonical digest.
        let mut card_mut = sample_valid_card();
        card_mut.preprocessing = "z-score-normalized".into();
        assert_ne!(card_a.canonical_digest(), card_mut.canonical_digest());
    }

    #[test]
    fn mutants_refuse_missing_failures_taint_leakage_detached_artifact_and_zero_audit() {
        // 1. Omitted known_failures refuses.
        let mut c1 = sample_valid_card();
        c1.known_failures.clear();
        assert!(matches!(
            c1.validate(),
            Err(LearnedCardError::InvalidCollection {
                field: "known_failures",
                len: 0
            })
        ));

        // 2. Direct validation-data reuse in training refuses.
        let mut c2 = sample_valid_card();
        c2.evaluation_datasets[0].dataset_id = "cooling-train-v1".into();
        assert!(matches!(
            c2.validate(),
            Err(LearnedCardError::ValidationPartitionTaint { .. })
        ));

        // 3. Transitive laundering via parent_taint_ids refuses.
        let mut c3 = sample_valid_card();
        c3.evaluation_datasets[0].dataset_id = "upstream-cal-seed-v0".into();
        assert!(matches!(
            c3.validate(),
            Err(LearnedCardError::ValidationPartitionTaint { .. })
        ));

        // 4. Same raw dataset bytes disguised under a renamed evaluation ID refuses by digest.
        let mut c4 = sample_valid_card();
        c4.evaluation_datasets[0].content_digest =
            ProvenanceHash::of_bytes(b"cooling-cal-v1-bytes");
        assert!(matches!(
            c4.validate(),
            Err(LearnedCardError::ValidationPartitionTaint { .. })
        ));

        // 5. Validation partition placed in training_datasets refuses.
        let mut c5 = sample_valid_card();
        c5.training_datasets[0].partition = DataPartitionRole::Validation;
        assert!(matches!(
            c5.validate(),
            Err(LearnedCardError::PartitionRoleMismatch { .. })
        ));

        // 6. Zero mandatory_audit_fraction (100% blind trust in skip) refuses.
        let mut c6 = sample_valid_card();
        c6.escalation.mandatory_audit_fraction = 0.0;
        assert!(matches!(
            c6.validate(),
            Err(LearnedCardError::InvalidNumeric {
                field: "escalation.mandatory_audit_fraction",
                ..
            })
        ));

        // 7. Cardless component & detached artifact digest refuse at registry gate.
        let mut reg = LearnedComponentRegistry::new();
        assert!(matches!(
            reg.bind_component("rogue", "missing", ProvenanceHash::of_bytes(b"x")),
            Err(LearnedCardError::MissingCard { .. })
        ));
        let card = sample_valid_card();
        reg.register_card(card.clone()).unwrap();
        assert!(matches!(
            reg.bind_component("heatsink_pod", &card.id, ProvenanceHash::of_bytes(b"other")),
            Err(LearnedCardError::ArtifactDetached { .. })
        ));
        reg.bind_component("heatsink_pod", &card.id, card.artifact_digest)
            .unwrap();
        assert!(matches!(
            reg.check_evaluation_taint("heatsink_pod", &["upstream-cal-seed-v0"], &[]),
            Err(LearnedCardError::ValidationPartitionTaint { .. })
        ));
    }

    #[test]
    fn unstated_calibration_and_failed_physics_residual_cap_authority_at_unverified() {
        let mut unstated = sample_valid_card();
        unstated.calibration = CalibrationStatus::Unstated {
            reason: "pre-calibration screening prototype".into(),
        };
        unstated.held_out_metrics[0].half_width = None;
        let comp = unstated.validate().expect("unstated calibration admitted visibly");
        assert_eq!(comp, CardCompleteness::UnstatedCalibration);
        assert_eq!(unstated.authority_ceiling(comp), None);
        assert!(unstated.to_canonical_json().contains("\"half_width\":\"NO-DATA\""));

        let mut bad_phys = sample_valid_card();
        bad_phys.physics_residual = PhysicsResidualCheck::Measured {
            invariant: "first_law_energy_balance".into(),
            max_residual: 0.25,
            unit: "W".into(),
            tolerance: 1.0e-3,
        };
        let comp_p = bad_phys.validate().expect("failed residual classified");
        assert_eq!(comp_p, CardCompleteness::PhysicsResidualFailed);
        assert_eq!(bad_phys.authority_ceiling(comp_p), None);
    }

    #[test]
    fn governed_pod_proposal_is_score_invariant_and_catches_adversarial_warm_start() {
        let snapshots = vec![
            vec![300.0, 310.0, 320.0],
            vec![305.0, 320.0, 335.0],
            vec![310.0, 330.0, 350.0],
        ];
        let model = pod(&snapshots, 0.99).expect("build POD");
        let governed =
            GovernedSurrogate::try_attach(model, sample_valid_card()).expect("attach card");

        // Property: verified outcome is invariant under arbitrary learned score changes.
        let p_low = governed.propose(InfluenceChannel::SurrogatePrediction, 0.01, |m| {
            m.reconstruct(&m.project(&[305.0, 320.0, 335.0]))[2]
        });
        let p_high = governed.propose(InfluenceChannel::SurrogatePrediction, 0.99999, |m| {
            m.reconstruct(&m.project(&[305.0, 320.0, 335.0]))[2]
        });
        assert_eq!(p_low.authority_ceiling(), Some(ColorRank::Estimated));
        assert_eq!(p_high.authority_ceiling(), Some(ColorRank::Estimated));

        let r_low = verify_proposal(&p_low, "fs-conduction::fem", 0.05, |&t| Ok(t + 0.0))
            .expect("verify low-score proposal");
        let r_high = verify_proposal(&p_high, "fs-conduction::fem", 0.05, |&t| Ok(t + 0.0))
            .expect("verify high-score proposal");
        assert_eq!(r_low.verified_value, r_high.verified_value);
        assert!(r_low.forced_audit_executed);

        // Self-verification by the proposer itself is refused.
        assert!(matches!(
            verify_proposal(&p_high, p_high.card_id(), 0.5, |&t| Ok(t)),
            Err(LearnedCardError::InvalidVerifier { .. })
        ));

        // Adversarial warm-start steering the solver to a different local basin is caught!
        let adversarial_ws = governed.propose(InfluenceChannel::WarmStart, 0.99, |_| 10.0_f64);
        let err = verify_warm_start_independence(
            &adversarial_ws,
            "fs-opt::lbfgs",
            &0.0_f64,
            1.0e-6,
            |&init| Ok(if init > 5.0 { 12.0 } else { 3.0 }),
        )
        .expect_err("adversarial basin-steering warm start must fail");
        assert!(matches!(
            err,
            LearnedCardError::WarmStartDriftRefusal { .. }
        ));

        // Start-independent solver passes warm-start independence drill cleanly.
        let ws_ok = verify_warm_start_independence(
            &adversarial_ws,
            "fs-opt::convex-newton",
            &0.0_f64,
            1.0e-9,
            |_init| Ok(3.0),
        )
        .expect("convex solver is start-independent");
        assert!(ws_ok.cold_start_verified);
        assert_eq!(ws_ok.verified_value, 3.0);
    }
}
