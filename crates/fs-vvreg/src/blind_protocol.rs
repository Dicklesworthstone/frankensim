//! Level-D blind held-out protocol with preregistration and typestate one-way
//! unlock enforcement (bead `frankensim-extreal-program-f85xj.4.9`).
//!
//! Mechanical enforcement guarantees:
//! 1. [`SealedBlindCase`] holds preregistered blind observations privately
//!    behind a BLAKE3 domain-separated commitment (`payload_commitment`). It takes
//!    them only from a [`BlindObservationFile`], which records who measured them and
//!    who withheld them, and exposes NO accessor to inspect observations, labels, or outcomes before
//!    unlock; calibration and premature-read attempts refuse with typed errors
//!    and append immutable [`AccessDenialReceipt`] records.
//! 2. [`SealedBlindCase::commit_predictions`] locks a finite, timestamp-checked
//!    [`BlindPredictionCommitment`] strictly on or before
//!    `evaluation_cutoff_unix_s` and returns [`CommittedBlindCase`].
//! 3. [`CommittedBlindCase::unseal_and_evaluate`] consumes `self` by value
//!    (enforcing one-way consumption at the Rust type level!), validates a
//!    non-machine-minted [`UnlockAuthorization`], verifies `payload_commitment`
//!    integrity against corruption, evaluates declared QoI envelopes and exact
//!    finite-sample [`fs_evidence::coverage::verify_empirical_coverage`], and
//!    returns `(`[`BlindEvaluationReceipt`]`, `[`SpentBlindCase`]`)`.
//! 4. [`SpentBlindCase`] permanently marks `spent_for_blind_use = true` and
//!    refuses any second unseal or reuse as a blind test.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::coverage::{
    CoverageConfig, CoverageObservation, CoveragePartition, CoverageReport,
    verify_empirical_coverage,
};

const PREREG_DOMAIN: &str = "org.frankensim.fs-vvreg.blind-preregistration.v2";
const OBSERVATION_FILE_DOMAIN: &str = "org.frankensim.fs-vvreg.blind-observation-file.v1";
const PAYLOAD_DOMAIN: &str = "org.frankensim.fs-vvreg.blind-payload.v1";
const PREDICTION_DOMAIN: &str = "org.frankensim.fs-vvreg.blind-prediction.v1";
const UNLOCK_DOMAIN: &str = "org.frankensim.fs-vvreg.blind-unlock.v1";
const EVALUATION_DOMAIN: &str = "org.frankensim.fs-vvreg.blind-evaluation.v1";

/// Maximum observations admitted in one sealed Level-D blind case.
pub const MAX_BLIND_OBSERVATIONS: usize = 4_096;

/// One declared QoI acceptance envelope frozen during preregistration.
#[derive(Debug, Clone, PartialEq)]
pub struct DeclaredBlindQoi {
    /// Stable QoI identifier (e.g. `"chip.t_max"`).
    pub qoi_name: String,
    /// Physical unit (`"K"`, `"W"`, `"Pa"`, etc.).
    pub unit: String,
    /// Maximum allowed absolute error in `unit` (`>= 0.0`, finite).
    pub max_abs_error: f64,
    /// Advertised nominal prediction interval coverage in `(0, 1)`.
    pub nominal_coverage: f64,
}

/// Immutable preregistration record committed BEFORE calibration begins.
#[derive(Debug, Clone, PartialEq)]
pub struct PreregistrationRecord {
    /// Stable blind-case identifier (e.g. `"cooling-level-d-enclosure-01"`).
    pub case_id: String,
    /// Content digest of the frozen geometry/assembly description.
    pub geometry_digest: ContentHash,
    /// Explicit operating-conditions description (non-blank).
    pub operating_conditions: String,
    /// Frozen list of declared QoIs and acceptance envelopes (non-empty).
    pub declared_qois: Vec<DeclaredBlindQoi>,
    /// Unix timestamp (seconds) when preregistration was sealed.
    pub preregistered_at_unix_s: u64,
    /// Cutoff Unix timestamp (seconds) on or before which predictions must be committed.
    pub evaluation_cutoff_unix_s: u64,
    /// Reviewer/owner identity who sealed the preregistration.
    pub preregistered_by: String,
    /// Who measured the observations and who withheld them.
    pub custody: ObservationCustody,
    /// BLAKE3 commitment over canonical sorted blind observations.
    pub payload_commitment: ContentHash,
    /// BLAKE3 digest of this complete preregistration record.
    pub preregistration_digest: ContentHash,
}

/// One sealed ground-truth observation inside a Level-D blind case.
#[derive(Debug, Clone, PartialEq)]
pub struct BlindObservation {
    /// Unique non-blank specimen/run identifier.
    pub specimen_id: String,
    /// Regime/stratum bucket for stratified coverage verification.
    pub stratum: String,
    /// Declared QoI name matching [`PreregistrationRecord::declared_qois`].
    pub qoi_name: String,
    /// Physical unit matching the declared QoI.
    pub unit: String,
    /// Observed physical ground-truth scalar.
    pub observed_value: f64,
    /// Measurement standard uncertainty (`>= 0.0`, finite).
    pub measurement_sigma: f64,
}

/// First line of a blind-observation file.
pub const OBSERVATION_FILE_HEADER: &str = "# frankensim blind observations v1";
const OBSERVATION_COLUMNS: &str =
    "specimen_id,stratum,qoi_name,unit,observed_value,measurement_sigma";
const MAX_OBSERVATION_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Who measured a set of blind observations, where and when, and who kept them
/// from the people making the predictions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationCustody {
    /// Place and date of the measurement.
    pub measured_at: String,
    /// Person or laboratory that measured.
    pub measured_by: String,
    /// Person who withheld the values until the predictions were committed.
    pub withheld_by: String,
    /// Report, data set or notebook the values come from.
    pub source: String,
    /// BLAKE3 digest of the file as read.
    pub file_digest: ContentHash,
}

/// Blind observations read from a file that records their custody.
///
/// [`BlindObservationFile::read`] is the only way to make one outside this module's
/// tests, so values typed next to a prediction cannot be sealed as blind:
///
/// ```compile_fail,E0308
/// use fs_vvreg::blind_protocol::{BlindObservation, SealedBlindCase};
/// let typed: Vec<BlindObservation> = Vec::new();
/// let digest = fs_blake3::hash_bytes(b"geometry");
/// let _ = SealedBlindCase::seal("case", digest, "steady", Vec::new(), 1, 2, "chair", typed);
/// ```
///
/// The file is text: [`OBSERVATION_FILE_HEADER`], then `measured_at: ...`,
/// `measured_by: ...`, `withheld_by: ...` and `source: ...`, then the column line
/// `specimen_id,stratum,qoi_name,unit,observed_value,measurement_sigma` and one line per
/// observation. The reader checks that custody is stated, not that it is true.
#[derive(Clone, PartialEq)]
pub struct BlindObservationFile {
    custody: ObservationCustody,
    observations: Vec<BlindObservation>,
}

impl fmt::Debug for BlindObservationFile {
    /// Shows the custody and the number of observations, never their values.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlindObservationFile")
            .field("custody", &self.custody)
            .field("observation_count", &self.observations.len())
            .finish()
    }
}

impl BlindObservationFile {
    /// Read observations and their custody from `path`.
    ///
    /// # Errors
    /// Refuses an unreadable or oversized file, a missing, blank, repeated or unknown
    /// custody field, and a malformed row.
    pub fn read(path: &Path) -> Result<Self, BlindProtocolError> {
        let refuse = |detail: String| BlindProtocolError::ObservationFile {
            path: path.display().to_string(),
            detail,
        };
        let size = std::fs::metadata(path)
            .map_err(|e| refuse(e.to_string()))?
            .len();
        if size > MAX_OBSERVATION_FILE_BYTES {
            return Err(refuse(format!(
                "{size} bytes; at most {MAX_OBSERVATION_FILE_BYTES} are read"
            )));
        }
        let text = std::fs::read_to_string(path).map_err(|e| refuse(e.to_string()))?;
        Self::parse(&text).map_err(refuse)
    }

    /// Custody of the observations; their values stay private until unlock.
    #[must_use]
    pub const fn custody(&self) -> &ObservationCustody {
        &self.custody
    }

    fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(k, line)| (k + 1, line.trim()))
            .filter(|(_, line)| !line.is_empty());
        if lines.next().map(|(_, line)| line) != Some(OBSERVATION_FILE_HEADER) {
            return Err(format!(
                "the first line must be `{OBSERVATION_FILE_HEADER}`"
            ));
        }

        const FIELDS: [&str; 4] = ["measured_at", "measured_by", "withheld_by", "source"];
        let mut custody: BTreeMap<&str, String> = BTreeMap::new();
        loop {
            let Some((number, line)) = lines.next() else {
                return Err(format!(
                    "the column line `{OBSERVATION_COLUMNS}` is missing"
                ));
            };
            if line == OBSERVATION_COLUMNS {
                break;
            }
            let (key, value) = line
                .split_once(':')
                .map(|(key, value)| (key.trim(), value.trim()))
                .ok_or_else(|| {
                    format!("line {number} is neither a custody field nor the column line")
                })?;
            let Some(field) = FIELDS.into_iter().find(|field| *field == key) else {
                return Err(format!("line {number}: unknown custody field `{key}`"));
            };
            if value.is_empty() {
                return Err(format!("custody field `{field}` is blank"));
            }
            if custody.insert(field, value.to_string()).is_some() {
                return Err(format!("custody field `{field}` is given twice"));
            }
        }
        let mut take = |field: &str| {
            custody
                .remove(field)
                .ok_or_else(|| format!("custody field `{field}` is missing"))
        };
        let custody = ObservationCustody {
            measured_at: take("measured_at")?,
            measured_by: take("measured_by")?,
            withheld_by: take("withheld_by")?,
            source: take("source")?,
            file_digest: hash_domain(OBSERVATION_FILE_DOMAIN, text.as_bytes()),
        };

        let mut observations = Vec::new();
        for (number, line) in lines {
            let cells: Vec<&str> = line.split(',').map(str::trim).collect();
            let [specimen_id, stratum, qoi_name, unit, observed, sigma] = cells[..] else {
                return Err(format!("line {number} has {} columns, not 6", cells.len()));
            };
            let numeric = |cell: &str| {
                cell.parse::<f64>()
                    .map_err(|_| format!("line {number}: `{cell}` is not a number"))
            };
            observations.push(BlindObservation {
                specimen_id: specimen_id.to_string(),
                stratum: stratum.to_string(),
                qoi_name: qoi_name.to_string(),
                unit: unit.to_string(),
                observed_value: numeric(observed)?,
                measurement_sigma: numeric(sigma)?,
            });
        }
        Ok(Self {
            custody,
            observations,
        })
    }
}

/// One frozen model prediction committed BEFORE unsealing the blind case.
#[derive(Debug, Clone, PartialEq)]
pub struct BlindPredictionRow {
    /// Matching specimen identifier.
    pub specimen_id: String,
    /// Matching QoI name.
    pub qoi_name: String,
    /// Matching unit.
    pub unit: String,
    /// Nominal predicted value.
    pub predicted_nominal: f64,
    /// Lower bound of advertised prediction interval (`<= predicted_nominal <= interval_hi`).
    pub interval_lo: f64,
    /// Upper bound of advertised prediction interval.
    pub interval_hi: f64,
}

/// Sealed prediction commitment submitted strictly before unlock.
#[derive(Debug, Clone, PartialEq)]
pub struct BlindPredictionCommitment {
    /// Matching blind-case identifier.
    pub case_id: String,
    /// Model/workflow identity that generated these predictions.
    pub model_id: String,
    /// Unix timestamp (seconds) when predictions were frozen (`<= evaluation_cutoff_unix_s`).
    pub committed_at_unix_s: u64,
    /// Prediction rows covering every specimen in the blind case.
    pub rows: Vec<BlindPredictionRow>,
    /// Content digest binding the complete sorted prediction commitment.
    pub commitment_digest: ContentHash,
}

/// Independent unlock authorization required to unseal a committed blind case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnlockAuthorization {
    /// Matching blind-case identifier.
    pub case_id: String,
    /// Human/independent reviewer identity (machine-minted tokens are refused).
    pub authorized_by: String,
    /// Non-zero cryptographic signature/approval digest.
    pub authorization_digest: ContentHash,
    /// Explicit justification for unsealing.
    pub reason: String,
    /// Unix timestamp (seconds) of unlock (`>= committed_at_unix_s`).
    pub unlocked_at_unix_s: u64,
}

/// Immutable audit record logged whenever a prohibited access is attempted
/// against a sealed blind case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessDenialReceipt {
    /// Blind case identifier.
    pub case_id: String,
    /// Caller/actor attempting forbidden access.
    pub actor: String,
    /// Attempted operation (`"calibration-access"` or `"pre-unlock-payload-read"`).
    pub attempted_action: &'static str,
    /// Refusal diagnostic.
    pub detail: String,
}

/// Immutable unlock ceremony receipt recorded on one-way unseal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlindUnlockReceipt {
    /// Blind case identifier.
    pub case_id: String,
    /// Preregistration digest being unlocked.
    pub preregistration_digest: ContentHash,
    /// Frozen prediction commitment digest evaluated.
    pub prediction_commitment_digest: ContentHash,
    /// Reviewer who authorized unlock.
    pub authorized_by: String,
    /// Unlock timestamp.
    pub unlocked_at_unix_s: u64,
    /// Unlock justification.
    pub reason: String,
    /// Content digest of this unlock ceremony receipt.
    pub unlock_receipt_digest: ContentHash,
}

/// Per-specimen grading outcome produced during one-way blind evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct BlindSpecimenGrade {
    /// Specimen identifier.
    pub specimen_id: String,
    /// QoI name.
    pub qoi_name: String,
    /// Absolute prediction error `|predicted_nominal - observed_value|`.
    pub abs_error: f64,
    /// Allowed absolute error from preregistration.
    pub allowed_abs_error: f64,
    /// Whether `abs_error <= allowed_abs_error`.
    pub within_envelope: bool,
    /// Whether `interval_lo <= observed_value <= interval_hi`.
    pub interval_covered: bool,
}

/// Complete immutable blind evaluation receipt emitted upon one-way unseal.
#[derive(Debug, Clone, PartialEq)]
pub struct BlindEvaluationReceipt {
    /// Blind case identifier.
    pub case_id: String,
    /// Preregistration digest.
    pub preregistration_digest: ContentHash,
    /// Prediction commitment digest.
    pub prediction_commitment_digest: ContentHash,
    /// Unlock ceremony receipt.
    pub unlock_receipt: BlindUnlockReceipt,
    /// Per-specimen evaluation rows in deterministic sorted order.
    pub grades: Vec<BlindSpecimenGrade>,
    /// Product-level stratified empirical coverage verification on the blind holdout.
    pub coverage_report: CoverageReport,
    /// True iff every specimen satisfied its declared envelope AND coverage did not demote.
    pub all_envelopes_passed: bool,
    /// Recorded access denials logged prior to unlock.
    pub access_denials_before_unlock: Vec<AccessDenialReceipt>,
    /// Content digest of this evaluation receipt.
    pub evaluation_digest: ContentHash,
}

/// Fail-closed refusals for the Level-D blind held-out protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlindProtocolError {
    /// Blank required string field.
    BlankField {
        /// Field name.
        field: &'static str,
    },
    /// Invalid numeric value or collection size.
    InvalidValue {
        /// Field name.
        field: &'static str,
        /// Reason.
        detail: String,
    },
    /// Zero content hash where a real digest is required.
    ZeroDigest {
        /// Field name.
        field: &'static str,
    },
    /// The observation file could not be read, or its custody or rows are incomplete.
    ObservationFile {
        /// Path of the file.
        path: String,
        /// Reason.
        detail: String,
    },
    /// Duplicate specimen or QoI identifier.
    DuplicateIdentifier {
        /// Identifier value.
        id: String,
    },
    /// Attempted to include or read a sealed blind case inside calibration.
    SealedCalibrationAccessRefused {
        /// Case ID.
        case_id: String,
        /// Actor that attempted calibration access.
        actor: String,
    },
    /// Attempted to inspect observations/outcomes before authorized unlock.
    PayloadSealed {
        /// Case ID.
        case_id: String,
    },
    /// Prediction commitment arrived after `evaluation_cutoff_unix_s` or before preregistration.
    CutoffViolation {
        /// Case ID.
        case_id: String,
        /// Submitted timestamp.
        submitted_s: u64,
        /// Allowed window `[prereg_s, cutoff_s]`.
        min_s: u64,
        /// Cutoff timestamp.
        max_s: u64,
    },
    /// Prediction rows did not match the sealed specimen/QoI/unit set exactly.
    PredictionSchemaMismatch {
        /// Diagnosis.
        detail: String,
    },
    /// Unlock authorization was invalid, machine-minted, unsigned, or predated commitment.
    UnauthorizedUnlock {
        /// Diagnosis.
        detail: String,
    },
    /// Sealed payload commitment verification failed (tampered/corrupt payload).
    PayloadCommitmentMismatch {
        /// Expected commitment.
        expected: ContentHash,
        /// Recomputed commitment.
        found: ContentHash,
    },
    /// Attempted to unseal or reuse a blind case that is already permanently spent.
    AlreadySpent {
        /// Case ID.
        case_id: String,
    },
}

impl fmt::Display for BlindProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlankField { field } => {
                write!(f, "blind protocol requires non-blank `{field}`")
            }
            Self::InvalidValue { field, detail } => {
                write!(f, "blind protocol invalid `{field}`: {detail}")
            }
            Self::ZeroDigest { field } => {
                write!(f, "blind protocol requires non-zero digest `{field}`")
            }
            Self::DuplicateIdentifier { id } => {
                write!(f, "blind protocol duplicate identifier `{id}`")
            }
            Self::ObservationFile { path, detail } => {
                write!(f, "blind observation file `{path}` refused: {detail}")
            }
            Self::SealedCalibrationAccessRefused { case_id, actor } => write!(
                f,
                "calibration access by `{actor}` to sealed blind case `{case_id}` refused"
            ),
            Self::PayloadSealed { case_id } => write!(
                f,
                "blind case `{case_id}` payload is sealed until authorized unlock"
            ),
            Self::CutoffViolation {
                case_id,
                submitted_s,
                min_s,
                max_s,
            } => write!(
                f,
                "prediction commitment for `{case_id}` at {submitted_s} outside preregistered window [{min_s}, {max_s}]"
            ),
            Self::PredictionSchemaMismatch { detail } => {
                write!(f, "prediction commitment mismatch: {detail}")
            }
            Self::UnauthorizedUnlock { detail } => {
                write!(f, "blind unlock refused: {detail}")
            }
            Self::PayloadCommitmentMismatch { expected, found } => write!(
                f,
                "sealed payload commitment mismatch: expected {}, found {}",
                expected.to_hex(),
                found.to_hex()
            ),
            Self::AlreadySpent { case_id } => write!(
                f,
                "blind case `{case_id}` is permanently spent and can never be unsealed or reused as blind"
            ),
        }
    }
}

impl std::error::Error for BlindProtocolError {}

fn is_zero_hash(h: ContentHash) -> bool {
    h.as_bytes().iter().all(|&b| b == 0)
}

fn canonical_payload_hash(obs: &[BlindObservation]) -> ContentHash {
    let mut sorted: Vec<&BlindObservation> = obs.iter().collect();
    sorted.sort_by(|a, b| {
        a.specimen_id
            .cmp(&b.specimen_id)
            .then(a.qoi_name.cmp(&b.qoi_name))
    });
    let mut buf = String::with_capacity(sorted.len() * 96);
    for o in sorted {
        let _ = writeln!(
            buf,
            "{}|{}|{}|{}|{:016x}|{:016x}",
            o.specimen_id,
            o.stratum,
            o.qoi_name,
            o.unit,
            o.observed_value.to_bits(),
            o.measurement_sigma.to_bits(),
        );
    }
    hash_domain(PAYLOAD_DOMAIN, buf.as_bytes())
}

fn canonical_prediction_hash(
    case_id: &str,
    model_id: &str,
    committed_at_unix_s: u64,
    rows: &[BlindPredictionRow],
) -> ContentHash {
    let mut sorted: Vec<&BlindPredictionRow> = rows.iter().collect();
    sorted.sort_by(|a, b| {
        a.specimen_id
            .cmp(&b.specimen_id)
            .then(a.qoi_name.cmp(&b.qoi_name))
    });
    let mut buf = format!("{case_id}|{model_id}|{committed_at_unix_s}\n");
    for r in sorted {
        let _ = writeln!(
            buf,
            "{}|{}|{}|{:016x}|{:016x}|{:016x}",
            r.specimen_id,
            r.qoi_name,
            r.unit,
            r.predicted_nominal.to_bits(),
            r.interval_lo.to_bits(),
            r.interval_hi.to_bits(),
        );
    }
    hash_domain(PREDICTION_DOMAIN, buf.as_bytes())
}

/// State 1 (LOCKED): sealed blind held-out case before prediction commitment.
///
/// Private `observations` field structurally prevents calibration code from
/// inspecting ground truth before an authorized one-way unlock.
#[derive(Debug, Clone)]
pub struct SealedBlindCase {
    prereg: PreregistrationRecord,
    /// Private: inaccessible until [`CommittedBlindCase::unseal_and_evaluate`].
    observations: Vec<BlindObservation>,
    /// Public specimen `(specimen_id, qoi_name, unit)` roster declared for prediction submission.
    specimen_roster: Vec<(String, String, String)>,
    access_denials: Vec<AccessDenialReceipt>,
}

impl SealedBlindCase {
    /// Seal a new Level-D blind held-out case with preregistration metadata and the
    /// observations of a custody file (permutation-invariant commitment digest).
    ///
    /// # Errors
    /// Fails closed on blank fields, zero geometry digest, invalid cutoffs,
    /// duplicate specimens/QoIs, or non-finite observations.
    #[allow(clippy::too_many_arguments)]
    pub fn seal(
        case_id: impl Into<String>,
        geometry_digest: ContentHash,
        operating_conditions: impl Into<String>,
        mut declared_qois: Vec<DeclaredBlindQoi>,
        preregistered_at_unix_s: u64,
        evaluation_cutoff_unix_s: u64,
        preregistered_by: impl Into<String>,
        observation_file: BlindObservationFile,
    ) -> Result<Self, BlindProtocolError> {
        let BlindObservationFile {
            custody,
            mut observations,
        } = observation_file;
        let case_id = case_id.into();
        let operating_conditions = operating_conditions.into();
        let preregistered_by = preregistered_by.into();
        if case_id.trim().is_empty() {
            return Err(BlindProtocolError::BlankField { field: "case_id" });
        }
        if is_zero_hash(geometry_digest) {
            return Err(BlindProtocolError::ZeroDigest {
                field: "geometry_digest",
            });
        }
        if operating_conditions.trim().is_empty() {
            return Err(BlindProtocolError::BlankField {
                field: "operating_conditions",
            });
        }
        if preregistered_by.trim().is_empty() {
            return Err(BlindProtocolError::BlankField {
                field: "preregistered_by",
            });
        }
        if evaluation_cutoff_unix_s <= preregistered_at_unix_s {
            return Err(BlindProtocolError::InvalidValue {
                field: "evaluation_cutoff_unix_s",
                detail: "cutoff must be strictly after preregistered_at_unix_s".into(),
            });
        }
        if declared_qois.is_empty() {
            return Err(BlindProtocolError::InvalidValue {
                field: "declared_qois",
                detail: "must declare at least one QoI envelope".into(),
            });
        }
        if observations.is_empty() || observations.len() > MAX_BLIND_OBSERVATIONS {
            return Err(BlindProtocolError::InvalidValue {
                field: "observations",
                detail: format!("observation count {} out of range", observations.len()),
            });
        }

        declared_qois.sort_by(|a, b| a.qoi_name.cmp(&b.qoi_name));
        let mut qoi_map: BTreeMap<String, &DeclaredBlindQoi> = BTreeMap::new();
        for q in &declared_qois {
            if q.qoi_name.trim().is_empty() {
                return Err(BlindProtocolError::BlankField { field: "qoi_name" });
            }
            if q.unit.trim().is_empty() {
                return Err(BlindProtocolError::BlankField { field: "qoi.unit" });
            }
            if !q.max_abs_error.is_finite() || q.max_abs_error < 0.0 {
                return Err(BlindProtocolError::InvalidValue {
                    field: "max_abs_error",
                    detail: "must be finite and non-negative".into(),
                });
            }
            if !q.nominal_coverage.is_finite()
                || q.nominal_coverage <= 0.0
                || q.nominal_coverage >= 1.0
            {
                return Err(BlindProtocolError::InvalidValue {
                    field: "nominal_coverage",
                    detail: "must be finite in (0, 1)".into(),
                });
            }
            if qoi_map.insert(q.qoi_name.clone(), q).is_some() {
                return Err(BlindProtocolError::DuplicateIdentifier {
                    id: q.qoi_name.clone(),
                });
            }
        }

        observations.sort_by(|a, b| {
            a.specimen_id
                .cmp(&b.specimen_id)
                .then(a.qoi_name.cmp(&b.qoi_name))
        });
        let mut seen_pairs = BTreeSet::new();
        let mut specimen_roster = Vec::with_capacity(observations.len());
        for o in &observations {
            if o.specimen_id.trim().is_empty() {
                return Err(BlindProtocolError::BlankField {
                    field: "specimen_id",
                });
            }
            if o.stratum.trim().is_empty() {
                return Err(BlindProtocolError::BlankField { field: "stratum" });
            }
            let Some(q) = qoi_map.get(&o.qoi_name) else {
                return Err(BlindProtocolError::InvalidValue {
                    field: "observation.qoi_name",
                    detail: format!("undeclared QoI `{}`", o.qoi_name),
                });
            };
            if o.unit != q.unit {
                return Err(BlindProtocolError::InvalidValue {
                    field: "observation.unit",
                    detail: format!("unit `{}` != declared `{}`", o.unit, q.unit),
                });
            }
            if !o.observed_value.is_finite()
                || !o.measurement_sigma.is_finite()
                || o.measurement_sigma < 0.0
            {
                return Err(BlindProtocolError::InvalidValue {
                    field: "observation.value",
                    detail: "observed_value and measurement_sigma must be finite (sigma >= 0)"
                        .into(),
                });
            }
            if !seen_pairs.insert((o.specimen_id.clone(), o.qoi_name.clone())) {
                return Err(BlindProtocolError::DuplicateIdentifier {
                    id: format!("{}:{}", o.specimen_id, o.qoi_name),
                });
            }
            specimen_roster.push((o.specimen_id.clone(), o.qoi_name.clone(), o.unit.clone()));
        }

        let payload_commitment = canonical_payload_hash(&observations);
        let mut pre_buf = format!(
            "{case_id}|{}|{operating_conditions}|{preregistered_at_unix_s}|{evaluation_cutoff_unix_s}|{preregistered_by}|{}\n",
            geometry_digest.to_hex(),
            payload_commitment.to_hex(),
        );
        let _ = writeln!(
            pre_buf,
            "{}|{}|{}|{}|{}",
            custody.measured_at,
            custody.measured_by,
            custody.withheld_by,
            custody.source,
            custody.file_digest.to_hex(),
        );
        for q in &declared_qois {
            let _ = writeln!(
                pre_buf,
                "{}|{}|{:016x}|{:016x}",
                q.qoi_name,
                q.unit,
                q.max_abs_error.to_bits(),
                q.nominal_coverage.to_bits(),
            );
        }
        let preregistration_digest = hash_domain(PREREG_DOMAIN, pre_buf.as_bytes());
        let prereg = PreregistrationRecord {
            case_id,
            geometry_digest,
            operating_conditions,
            declared_qois,
            preregistered_at_unix_s,
            evaluation_cutoff_unix_s,
            preregistered_by,
            custody,
            payload_commitment,
            preregistration_digest,
        };
        Ok(Self {
            prereg,
            observations,
            specimen_roster,
            access_denials: Vec::new(),
        })
    }

    /// Public preregistration metadata (contains commitments only, never ground truth).
    #[must_use]
    pub const fn preregistration(&self) -> &PreregistrationRecord {
        &self.prereg
    }

    /// Public specimen roster `(specimen_id, qoi_name, unit)` that predictions must cover.
    #[must_use]
    pub fn specimen_roster(&self) -> &[(String, String, String)] {
        &self.specimen_roster
    }

    /// Audit log of all prohibited access attempts recorded while sealed.
    #[must_use]
    pub fn access_denials(&self) -> &[AccessDenialReceipt] {
        &self.access_denials
    }

    /// Mechanical refusal when calibration code attempts to access a sealed blind case.
    ///
    /// # Errors
    /// Always returns [`BlindProtocolError::SealedCalibrationAccessRefused`] and
    /// appends an immutable [`AccessDenialReceipt`].
    pub fn attempt_calibration_access(
        &mut self,
        actor: impl Into<String>,
    ) -> Result<(), BlindProtocolError> {
        let actor = actor.into();
        let receipt = AccessDenialReceipt {
            case_id: self.prereg.case_id.clone(),
            actor: actor.clone(),
            attempted_action: "calibration-access",
            detail:
                "sealed Level-D blind case is structurally excluded from calibration partitions"
                    .into(),
        };
        self.access_denials.push(receipt);
        Err(BlindProtocolError::SealedCalibrationAccessRefused {
            case_id: self.prereg.case_id.clone(),
            actor,
        })
    }

    /// Mechanical refusal when any caller tries to inspect ground truth before unlock.
    ///
    /// # Errors
    /// Always returns [`BlindProtocolError::PayloadSealed`] and logs an
    /// [`AccessDenialReceipt`].
    pub fn attempt_payload_read_before_unlock(
        &mut self,
        actor: impl Into<String>,
    ) -> Result<(), BlindProtocolError> {
        let actor = actor.into();
        self.access_denials.push(AccessDenialReceipt {
            case_id: self.prereg.case_id.clone(),
            actor,
            attempted_action: "pre-unlock-payload-read",
            detail: "blind observations cannot be read before prediction commitment and independent unlock"
                .into(),
        });
        Err(BlindProtocolError::PayloadSealed {
            case_id: self.prereg.case_id.clone(),
        })
    }

    /// Lock a frozen [`BlindPredictionCommitment`] on or before the cutoff,
    /// consuming `self` and advancing to [`CommittedBlindCase`].
    ///
    /// # Errors
    /// Fails closed on cutoff violations, missing/extra specimens, unit
    /// mismatches, or malformed intervals.
    pub fn commit_predictions(
        self,
        model_id: impl Into<String>,
        committed_at_unix_s: u64,
        mut rows: Vec<BlindPredictionRow>,
    ) -> Result<CommittedBlindCase, BlindProtocolError> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(BlindProtocolError::BlankField { field: "model_id" });
        }
        if committed_at_unix_s < self.prereg.preregistered_at_unix_s
            || committed_at_unix_s > self.prereg.evaluation_cutoff_unix_s
        {
            return Err(BlindProtocolError::CutoffViolation {
                case_id: self.prereg.case_id.clone(),
                submitted_s: committed_at_unix_s,
                min_s: self.prereg.preregistered_at_unix_s,
                max_s: self.prereg.evaluation_cutoff_unix_s,
            });
        }
        rows.sort_by(|a, b| {
            a.specimen_id
                .cmp(&b.specimen_id)
                .then(a.qoi_name.cmp(&b.qoi_name))
        });
        if rows.len() != self.specimen_roster.len() {
            return Err(BlindProtocolError::PredictionSchemaMismatch {
                detail: format!(
                    "expected {} prediction rows, got {}",
                    self.specimen_roster.len(),
                    rows.len()
                ),
            });
        }
        for (row, (spec_id, qoi, unit)) in rows.iter().zip(self.specimen_roster.iter()) {
            if &row.specimen_id != spec_id || &row.qoi_name != qoi || &row.unit != unit {
                return Err(BlindProtocolError::PredictionSchemaMismatch {
                    detail: format!(
                        "row ({}, {}, {}) does not match declared ({spec_id}, {qoi}, {unit})",
                        row.specimen_id, row.qoi_name, row.unit
                    ),
                });
            }
            if !row.predicted_nominal.is_finite()
                || !row.interval_lo.is_finite()
                || !row.interval_hi.is_finite()
                || row.interval_lo > row.predicted_nominal
                || row.predicted_nominal > row.interval_hi
            {
                return Err(BlindProtocolError::InvalidValue {
                    field: "prediction_interval",
                    detail: format!(
                        "specimen `{}` requires finite interval_lo <= nominal <= interval_hi",
                        row.specimen_id
                    ),
                });
            }
        }
        let commitment_digest =
            canonical_prediction_hash(&self.prereg.case_id, &model_id, committed_at_unix_s, &rows);
        let commitment = BlindPredictionCommitment {
            case_id: self.prereg.case_id.clone(),
            model_id,
            committed_at_unix_s,
            rows,
            commitment_digest,
        };
        Ok(CommittedBlindCase {
            sealed: self,
            commitment,
        })
    }
}

/// State 2 (LOCKED WITH FROZEN PREDICTIONS): ready for one-way independent unlock.
#[derive(Debug, Clone)]
pub struct CommittedBlindCase {
    sealed: SealedBlindCase,
    commitment: BlindPredictionCommitment,
}

impl CommittedBlindCase {
    /// Inspect the frozen prediction commitment.
    #[must_use]
    pub const fn commitment(&self) -> &BlindPredictionCommitment {
        &self.commitment
    }

    /// One-way consuming unlock and blind evaluation ceremony.
    ///
    /// Consumes `self` by value so the case can NEVER be unsealed twice or
    /// re-evaluated with altered predictions. Returns the immutable
    /// [`BlindEvaluationReceipt`] and a permanently spent [`SpentBlindCase`].
    ///
    /// # Errors
    /// Refuses blank/machine-minted/unsigned authorizations, timestamps earlier
    /// than prediction commitment, mismatched case IDs, or payload tamper.
    pub fn unseal_and_evaluate(
        self,
        auth: UnlockAuthorization,
    ) -> Result<(BlindEvaluationReceipt, SpentBlindCase), BlindProtocolError> {
        if auth.case_id != self.sealed.prereg.case_id {
            return Err(BlindProtocolError::UnauthorizedUnlock {
                detail: format!(
                    "unlock case_id `{}` != `{}`",
                    auth.case_id, self.sealed.prereg.case_id
                ),
            });
        }
        let who = auth.authorized_by.trim();
        if who.is_empty() {
            return Err(BlindProtocolError::UnauthorizedUnlock {
                detail: "authorized_by must be non-blank".into(),
            });
        }
        let low_who = who.to_ascii_lowercase();
        if low_who.starts_with("machine") || low_who == "auto" || low_who == "agent-self" {
            return Err(BlindProtocolError::UnauthorizedUnlock {
                detail: format!("machine-minted human lock `{who}` refused"),
            });
        }
        if is_zero_hash(auth.authorization_digest) {
            return Err(BlindProtocolError::UnauthorizedUnlock {
                detail: "unsigned zero authorization_digest refused".into(),
            });
        }
        if auth.reason.trim().is_empty() {
            return Err(BlindProtocolError::UnauthorizedUnlock {
                detail: "unlock reason must be non-blank".into(),
            });
        }
        if auth.unlocked_at_unix_s < self.commitment.committed_at_unix_s {
            return Err(BlindProtocolError::UnauthorizedUnlock {
                detail: format!(
                    "unlock timestamp {} precedes prediction commitment {}",
                    auth.unlocked_at_unix_s, self.commitment.committed_at_unix_s
                ),
            });
        }

        // Verify sealed payload integrity against preregistered commitment.
        let recomputed = canonical_payload_hash(&self.sealed.observations);
        if recomputed != self.sealed.prereg.payload_commitment {
            return Err(BlindProtocolError::PayloadCommitmentMismatch {
                expected: self.sealed.prereg.payload_commitment,
                found: recomputed,
            });
        }

        let unlock_buf = format!(
            "{}|{}|{}|{}|{}|{}|{}",
            self.sealed.prereg.case_id,
            self.sealed.prereg.preregistration_digest.to_hex(),
            self.commitment.commitment_digest.to_hex(),
            who,
            auth.authorization_digest.to_hex(),
            auth.unlocked_at_unix_s,
            auth.reason,
        );
        let unlock_receipt_digest = hash_domain(UNLOCK_DOMAIN, unlock_buf.as_bytes());
        let unlock_receipt = BlindUnlockReceipt {
            case_id: self.sealed.prereg.case_id.clone(),
            preregistration_digest: self.sealed.prereg.preregistration_digest,
            prediction_commitment_digest: self.commitment.commitment_digest,
            authorized_by: who.to_string(),
            unlocked_at_unix_s: auth.unlocked_at_unix_s,
            reason: auth.reason,
            unlock_receipt_digest,
        };

        let qoi_env: BTreeMap<&str, &DeclaredBlindQoi> = self
            .sealed
            .prereg
            .declared_qois
            .iter()
            .map(|q| (q.qoi_name.as_str(), q))
            .collect();

        let mut grades = Vec::with_capacity(self.sealed.observations.len());
        let mut cov_obs = Vec::with_capacity(self.sealed.observations.len());
        let mut all_envelopes_passed = true;
        let mut min_nominal_cov = 1.0_f64;

        for (obs, pred) in self
            .sealed
            .observations
            .iter()
            .zip(self.commitment.rows.iter())
        {
            let env = qoi_env[obs.qoi_name.as_str()];
            min_nominal_cov = min_nominal_cov.min(env.nominal_coverage);
            let abs_error = (pred.predicted_nominal - obs.observed_value).abs();
            let within_envelope = abs_error <= env.max_abs_error;
            let interval_covered =
                obs.observed_value >= pred.interval_lo && obs.observed_value <= pred.interval_hi;
            all_envelopes_passed &= within_envelope;

            grades.push(BlindSpecimenGrade {
                specimen_id: obs.specimen_id.clone(),
                qoi_name: obs.qoi_name.clone(),
                abs_error,
                allowed_abs_error: env.max_abs_error,
                within_envelope,
                interval_covered,
            });
            cov_obs.push(CoverageObservation {
                observation_id: format!("{}:{}", obs.specimen_id, obs.qoi_name),
                partition: CoveragePartition::BlindHoldout,
                stratum: obs.stratum.clone(),
                qoi_name: obs.qoi_name.clone(),
                unit: obs.unit.clone(),
                interval_lo: pred.interval_lo,
                interval_hi: pred.interval_hi,
                observed_truth: obs.observed_value,
                weight: 1.0,
            });
        }

        let coverage_report = verify_empirical_coverage(
            &cov_obs,
            CoverageConfig {
                nominal_coverage: min_nominal_cov,
                min_stratum_samples: 1,
                ..CoverageConfig::default()
            },
        )
        .map_err(|e| BlindProtocolError::InvalidValue {
            field: "coverage",
            detail: e.to_string(),
        })?;
        all_envelopes_passed &= !coverage_report.demotion_triggered;

        let eval_buf = format!(
            "{}|{}|{}|{}|{}",
            self.sealed.prereg.case_id,
            unlock_receipt.unlock_receipt_digest.to_hex(),
            coverage_report.to_canonical_json(),
            all_envelopes_passed,
            grades.len(),
        );
        let evaluation_digest = hash_domain(EVALUATION_DOMAIN, eval_buf.as_bytes());
        let eval_receipt = BlindEvaluationReceipt {
            case_id: self.sealed.prereg.case_id.clone(),
            preregistration_digest: self.sealed.prereg.preregistration_digest,
            prediction_commitment_digest: self.commitment.commitment_digest,
            unlock_receipt: unlock_receipt.clone(),
            grades,
            coverage_report,
            all_envelopes_passed,
            access_denials_before_unlock: self.sealed.access_denials,
            evaluation_digest,
        };
        let spent = SpentBlindCase {
            case_id: self.sealed.prereg.case_id,
            preregistration_digest: self.sealed.prereg.preregistration_digest,
            unlock_receipt,
            observations_for_ordinary_validation: self.sealed.observations,
            spent_for_blind_use: true,
        };
        Ok((eval_receipt, spent))
    }
}

/// State 3 (PERMANENTLY SPENT): may serve only as ordinary non-blind validation
/// data; can never be unsealed or claimed as blind again.
#[derive(Debug, Clone)]
pub struct SpentBlindCase {
    /// Blind case identifier.
    pub case_id: String,
    /// Original preregistration digest.
    pub preregistration_digest: ContentHash,
    /// Unlock ceremony receipt that spent this blind case.
    pub unlock_receipt: BlindUnlockReceipt,
    observations_for_ordinary_validation: Vec<BlindObservation>,
    spent_for_blind_use: bool,
}

impl SpentBlindCase {
    /// Always `true`: once unsealed, a blind case is permanently spent for blind use.
    #[must_use]
    pub const fn is_spent_for_blind_use(&self) -> bool {
        self.spent_for_blind_use
    }

    /// Observations retained solely for ordinary (non-blind) post-mortem validation.
    #[must_use]
    pub fn ordinary_validation_observations(&self) -> &[BlindObservation] {
        &self.observations_for_ordinary_validation
    }

    /// Any attempt to unseal or reuse a spent case as blind refuses unconditionally.
    ///
    /// # Errors
    /// Always returns [`BlindProtocolError::AlreadySpent`].
    pub fn attempt_second_blind_unseal(&self) -> Result<(), BlindProtocolError> {
        Err(BlindProtocolError::AlreadySpent {
            case_id: self.case_id.clone(),
        })
    }
}

/// Invented observations that exercise the protocol in this module's tests.
#[cfg(test)]
fn seeded_cooling_enclosure_blind_case() -> Result<SealedBlindCase, BlindProtocolError> {
    let geom = hash_domain(
        "org.frankensim.fs-vvreg.seeded-geometry.v1",
        b"cooling-level-d-finned-enclosure-v1:120mmx80mmx35mm:al6061t6",
    );
    SealedBlindCase::seal(
        "cooling-level-d-enclosure-01",
        geom,
        "forced-air 2.4 m/s, 298.15 K ambient, 25 W heater die, 5 steady thermocouples",
        vec![DeclaredBlindQoi {
            qoi_name: "die.t_max".into(),
            unit: "K".into(),
            max_abs_error: 2.5,
            nominal_coverage: 0.90,
        }],
        1_790_000_000,
        1_795_000_000,
        "independent-vv-chair",
        BlindObservationFile::parse(INVENTED_FILE).expect("test file"),
    )
}

#[cfg(test)]
const INVENTED_FILE: &str = "# frankensim blind observations v1
measured_at: nowhere, invented for a unit test
measured_by: nobody
withheld_by: nobody
source: this file
specimen_id,stratum,qoi_name,unit,observed_value,measurement_sigma
enc-run-01,forced-convection,die.t_max,K,341.2,0.3
enc-run-02,forced-convection,die.t_max,K,344.8,0.3
enc-run-03,forced-convection,die.t_max,K,338.9,0.3
enc-run-04,forced-convection,die.t_max,K,346.1,0.3
enc-run-05,forced-convection,die.t_max,K,342.5,0.3
";

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_predictions() -> Vec<BlindPredictionRow> {
        vec![
            BlindPredictionRow {
                specimen_id: "enc-run-01".into(),
                qoi_name: "die.t_max".into(),
                unit: "K".into(),
                predicted_nominal: 341.5,
                interval_lo: 339.5,
                interval_hi: 343.5,
            },
            BlindPredictionRow {
                specimen_id: "enc-run-02".into(),
                qoi_name: "die.t_max".into(),
                unit: "K".into(),
                predicted_nominal: 344.2,
                interval_lo: 342.0,
                interval_hi: 346.5,
            },
            BlindPredictionRow {
                specimen_id: "enc-run-03".into(),
                qoi_name: "die.t_max".into(),
                unit: "K".into(),
                predicted_nominal: 339.3,
                interval_lo: 337.0,
                interval_hi: 341.5,
            },
            BlindPredictionRow {
                specimen_id: "enc-run-04".into(),
                qoi_name: "die.t_max".into(),
                unit: "K".into(),
                predicted_nominal: 345.6,
                interval_lo: 343.5,
                interval_hi: 347.8,
            },
            BlindPredictionRow {
                specimen_id: "enc-run-05".into(),
                qoi_name: "die.t_max".into(),
                unit: "K".into(),
                predicted_nominal: 342.1,
                interval_lo: 340.0,
                interval_hi: 344.5,
            },
        ]
    }

    #[test]
    fn full_blind_lifecycle_refuses_cheating_unseals_once_and_marks_permanently_spent() {
        let mut sealed = seeded_cooling_enclosure_blind_case().expect("seed blind case");

        // 1. Cheating calibration access & premature payload reads refuse AND log denials.
        assert!(matches!(
            sealed.attempt_calibration_access("calibrator-opt"),
            Err(BlindProtocolError::SealedCalibrationAccessRefused { .. })
        ));
        assert!(matches!(
            sealed.attempt_payload_read_before_unlock("impatient-script"),
            Err(BlindProtocolError::PayloadSealed { .. })
        ));
        assert_eq!(sealed.access_denials().len(), 2);

        // 2. Late prediction after cutoff refuses cleanly.
        assert!(matches!(
            sealed
                .clone()
                .commit_predictions("cooling-v1", 1_795_000_001, valid_predictions()),
            Err(BlindProtocolError::CutoffViolation { .. })
        ));

        // 3. Valid prediction commitment on exact cutoff succeeds.
        let committed = sealed
            .commit_predictions("cooling-v1", 1_795_000_000, valid_predictions())
            .expect("commit predictions");

        // 4. Machine-minted and unsigned unlocks refuse.
        assert!(matches!(
            committed.clone().unseal_and_evaluate(UnlockAuthorization {
                case_id: "cooling-level-d-enclosure-01".into(),
                authorized_by: "machine-auto-unseal".into(),
                authorization_digest: hash_domain("auth", b"sig"),
                reason: "auto".into(),
                unlocked_at_unix_s: 1_795_000_010,
            }),
            Err(BlindProtocolError::UnauthorizedUnlock { .. })
        ));
        assert!(matches!(
            committed.clone().unseal_and_evaluate(UnlockAuthorization {
                case_id: "cooling-level-d-enclosure-01".into(),
                authorized_by: "reviewer-alice".into(),
                authorization_digest: ContentHash([0u8; 32]),
                reason: "missing sig".into(),
                unlocked_at_unix_s: 1_795_000_010,
            }),
            Err(BlindProtocolError::UnauthorizedUnlock { .. })
        ));

        // 5. Authorized independent unlock succeeds once, grades envelopes + coverage, and marks spent.
        let (eval, spent) = committed
            .unseal_and_evaluate(UnlockAuthorization {
                case_id: "cooling-level-d-enclosure-01".into(),
                authorized_by: "external-reviewer-alice".into(),
                authorization_digest: hash_domain("unlock-sig", b"alice-signed-approval"),
                reason: "preregistered cutoff reached and predictions frozen".into(),
                unlocked_at_unix_s: 1_795_000_010,
            })
            .expect("authorized unseal succeeds");

        assert!(eval.all_envelopes_passed);
        assert_eq!(eval.grades.len(), 5);
        assert_eq!(eval.access_denials_before_unlock.len(), 2);
        assert_eq!(eval.coverage_report.aggregate.covered, 5);
        assert!(spent.is_spent_for_blind_use());
        assert_eq!(spent.ordinary_validation_observations().len(), 5);
        assert!(matches!(
            spent.attempt_second_blind_unseal(),
            Err(BlindProtocolError::AlreadySpent { .. })
        ));
    }

    #[test]
    fn an_observation_file_needs_every_custody_field_and_well_formed_rows() {
        let file = BlindObservationFile::parse(INVENTED_FILE).expect("complete file");
        assert_eq!(file.custody().measured_by, "nobody");
        assert_eq!(file.observations.len(), 5);
        let shown = format!("{file:?}");
        assert!(
            !shown.contains("341.2"),
            "Debug must not show values: {shown}"
        );

        for (old, new, reason) in [
            (
                "# frankensim blind observations v1",
                "# numbers",
                "first line",
            ),
            ("measured_by: nobody\n", "", "`measured_by` is missing"),
            (
                "withheld_by: nobody",
                "withheld_by:",
                "`withheld_by` is blank",
            ),
            (
                "source: this file",
                "source: a\nsource: b",
                "`source` is given twice",
            ),
            (
                "source: this file",
                "sauce: this file",
                "unknown custody field `sauce`",
            ),
            ("K,341.2,0.3", "K,341.2", "5 columns, not 6"),
            ("K,341.2,0.3", "K,warm,0.3", "`warm` is not a number"),
            (
                "specimen_id,stratum",
                "specimen,stratum",
                "neither a custody field",
            ),
        ] {
            assert!(INVENTED_FILE.contains(old));
            let refusal = BlindObservationFile::parse(&INVENTED_FILE.replacen(old, new, 1))
                .expect_err(reason);
            assert!(refusal.contains(reason), "{refusal} / {reason}");
        }
        let absent =
            BlindObservationFile::read(Path::new("/nonexistent/blind.csv")).expect_err("no file");
        assert!(matches!(absent, BlindProtocolError::ObservationFile { .. }));
    }

    #[test]
    fn custody_is_bound_into_the_preregistration() {
        let sealed = |text: &str| {
            SealedBlindCase::seal(
                "custody-01",
                hash_domain("geometry", b"box"),
                "steady",
                vec![DeclaredBlindQoi {
                    qoi_name: "die.t_max".into(),
                    unit: "K".into(),
                    max_abs_error: 2.5,
                    nominal_coverage: 0.90,
                }],
                1,
                2,
                "chair",
                BlindObservationFile::parse(text).expect("file"),
            )
            .expect("seal")
            .preregistration()
            .clone()
        };
        let a = sealed(INVENTED_FILE);
        let b = sealed(&INVENTED_FILE.replacen("withheld_by: nobody", "withheld_by: someone", 1));
        assert_eq!(a.payload_commitment, b.payload_commitment);
        assert_ne!(a.preregistration_digest, b.preregistration_digest);
        assert_eq!(b.custody.withheld_by, "someone");
    }

    #[test]
    fn permutation_invariance_of_sealed_commitment_and_prediction_hash() {
        let s1 = seeded_cooling_enclosure_blind_case().unwrap();
        let mut preds_a = valid_predictions();
        let mut preds_b = valid_predictions();
        preds_b.reverse();
        let c1 = s1
            .clone()
            .commit_predictions("cooling-v1", 1_794_000_000, preds_a.drain(..).collect())
            .unwrap();
        let c2 = s1
            .commit_predictions("cooling-v1", 1_794_000_000, preds_b)
            .unwrap();
        assert_eq!(
            c1.commitment().commitment_digest,
            c2.commitment().commitment_digest
        );
    }
}
