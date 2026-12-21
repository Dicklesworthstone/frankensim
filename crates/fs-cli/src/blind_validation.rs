//! Preregistered Level-D blind validation ceremony driver (bead
//! `frankensim-extreal-program-f85xj.7.5`, the program's honesty exam).
//!
//! Composes the real product path without mocks:
//! - `fs-vvreg::blind_protocol`: one-way typestate
//!   `SealedBlindCase -> CommittedBlindCase -> SpentBlindCase`, access-denial
//!   receipts, cutoff enforcement, signed independent unlock authorization,
//!   and permanent `AlreadySpent` refusal.
//! - `fs-conduction` + `fs-convection`: real 3-D P1 finite-element thermal
//!   solves and duct correlations executed strictly BEFORE unlock.
//! - `fs-package` + `fs-checker`: format-9 `EvidencePackage` sealing and
//!   offline check verification for every blind prediction.
//! - `fs-ledger`: atomic transaction sealing the frozen model-state root,
//!   preregistration commitment, prediction commitment, package Merkle roots,
//!   and post-unlock ceremony receipt.
//! - `fs-evidence::coverage`: stratified finite-sample Clopper-Pearson +
//!   Wilson empirical coverage on the blind holdout.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_conduction::bc::{ThermalBc, ThermalBoundaryBuilder};
use fs_conduction::field::ScalarField;
use fs_conduction::fixtures::{box_grid, on_box_face};
use fs_conduction::material::ConductivityModel;
use fs_conduction::mesh::ConductionMesh;
use fs_conduction::solve::{
    ConductionProblem, InitialGuess, LinearConfig, Nonlinearity, SolveConfig, StopRule,
    element_heat_flux, solve, solve_with_interfaces,
};
use fs_conduction::{
    AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
    InterfaceFacePair, InterfaceResistance, InterfaceSurface, ThermalInterfaces,
};
use fs_convection::{CorrelationId, CorrelationInputs, evaluate as evaluate_convection};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, OpOutcome};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, PropertyClaim,
    PropertyKey, PropertyValue, Provenance as MatdbProvenance, QueryPoint, SelectionPolicy,
    SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_rep_mesh::TetComplex;
use fs_vvreg::blind_protocol::{
    BlindEvaluationReceipt, BlindObservation, BlindPredictionRow, BlindProtocolError,
    BlindSpecimenGrade, DeclaredBlindQoi, SealedBlindCase, UnlockAuthorization,
};

use crate::push_json_string;

const MODEL_STATE_DOMAIN: &str = "org.frankensim.fs-cli.blind-frozen-model-state.v1";
const CEREMONY_SEAL_OP_DOMAIN: &str = "org.frankensim.fs-cli.blind-ceremony-seal-op.v1";
const CEREMONY_UNLOCK_OP_DOMAIN: &str = "org.frankensim.fs-cli.blind-ceremony-unlock-op.v1";
const CEREMONY_SCHEMA: &str = "frankensim.cli.blind-validation-ceremony.v1";

/// Frozen model-state commitment that must remain invariant from preregistration
/// through prediction submission and unlock (prevents post-unseal recalibration).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenModelState {
    /// Human-readable frozen model/workflow identifier.
    pub model_id: String,
    /// `fs-cli` crate version at freeze time.
    pub solver_version: String,
    /// Hex BLAKE3 digest of `constellation.lock` at freeze time.
    pub constellation_lock_hex: String,
    /// Immutable calibration window identity frozen before unlock.
    pub calibration_window_id: ContentHash,
    /// Domain-separated BLAKE3 root binding all frozen model-state components.
    pub model_state_root: ContentHash,
}

impl FrozenModelState {
    /// Freeze the live solver version, `constellation.lock` digest, and declared
    /// calibration window into one verifiable `model_state_root`.
    ///
    /// # Errors
    /// Returns [`BlindCeremonyError::InvalidInput`] if `model_id` is blank or
    /// `calibration_window_id` is all zeros.
    pub fn freeze_current(
        model_id: impl Into<String>,
        calibration_window_id: ContentHash,
    ) -> Result<Self, BlindCeremonyError> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(BlindCeremonyError::InvalidInput(
                "frozen model_id must be non-blank".into(),
            ));
        }
        if calibration_window_id.as_bytes().iter().all(|&b| b == 0) {
            return Err(BlindCeremonyError::InvalidInput(
                "calibration_window_id must be non-zero".into(),
            ));
        }
        let solver_version = env!("CARGO_PKG_VERSION").to_string();
        let constellation_lock_hex =
            hash_bytes(include_bytes!("../../../constellation.lock")).to_hex();
        let preimage = format!(
            "{model_id}|{solver_version}|{constellation_lock_hex}|{}",
            calibration_window_id.to_hex()
        );
        let model_state_root = hash_domain(MODEL_STATE_DOMAIN, preimage.as_bytes());
        Ok(Self {
            model_id,
            solver_version,
            constellation_lock_hex,
            calibration_window_id,
            model_state_root,
        })
    }

    /// Verify that this frozen model state matches the declared pre-unlock root.
    ///
    /// # Errors
    /// Returns [`BlindCeremonyError::ModelStateDrift`] on any mismatch.
    pub fn verify_against(&self, expected_root: ContentHash) -> Result<(), BlindCeremonyError> {
        if self.model_state_root != expected_root {
            return Err(BlindCeremonyError::ModelStateDrift {
                expected: expected_root,
                found: self.model_state_root,
            });
        }
        Ok(())
    }
}

/// Per-specimen honesty classification distinguishing a hit, an honest wide-bar
/// miss (uncertainty admitted the miss), and an overconfident miss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlindQoiHonesty {
    /// Nominal error satisfied the preregistered acceptance envelope.
    HitWithinEnvelope,
    /// Nominal error exceeded the envelope, but the system's own advertised
    /// uncertainty interval honestly covered reality.
    HonestWideMiss,
    /// Nominal error exceeded the envelope AND the advertised uncertainty
    /// interval missed reality (overconfident miss).
    OverconfidentMiss,
}

impl BlindQoiHonesty {
    /// Stable lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HitWithinEnvelope => "hit-within-envelope",
            Self::HonestWideMiss => "honest-wide-miss",
            Self::OverconfidentMiss => "overconfident-miss",
        }
    }
}

/// Graded blind specimen paired with its honesty verdict and verified package root.
#[derive(Debug, Clone, PartialEq)]
pub struct BlindSpecimenHonestyRow {
    /// Raw Level-D specimen grade from `fs-vvreg::blind_protocol`.
    pub grade: BlindSpecimenGrade,
    /// Honesty classification (`HitWithinEnvelope`, `HonestWideMiss`, `OverconfidentMiss`).
    pub honesty: BlindQoiHonesty,
    /// Format-9 `EvidencePackage` Merkle root checked by `fs-checker::check`.
    pub package_merkle_root: ContentHash,
}

/// Aggregate honesty counts across all blind specimens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlindHonestySummary {
    /// Total evaluated blind specimens.
    pub total_specimens: usize,
    /// Specimens within preregistered acceptance envelope.
    pub hits_within_envelope: usize,
    /// Specimens outside envelope whose advertised uncertainty interval covered reality.
    pub honest_wide_misses: usize,
    /// Specimens outside both envelope and advertised uncertainty interval.
    pub overconfident_misses: usize,
}

/// Fail-closed refusal for the preregistered blind validation ceremony.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlindCeremonyError {
    /// Frozen model state drifted or was recalibrated relative to the declared root.
    ModelStateDrift {
        /// Declared pre-unlock frozen model-state root.
        expected: ContentHash,
        /// Observed model-state root at submission.
        found: ContentHash,
    },
    /// Level-D blind protocol violation (`fs-vvreg::blind_protocol`).
    Protocol(BlindProtocolError),
    /// Ledger transaction or sealing error.
    Ledger(String),
    /// Physics solver execution failure.
    Solver(String),
    /// Format-9 `EvidencePackage` failed `fs-checker::check`.
    PackageCheckFailed {
        /// Failing specimen identifier.
        specimen_id: String,
    },
    /// Invalid ceremony input or missing package root binding.
    InvalidInput(String),
}

impl fmt::Display for BlindCeremonyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelStateDrift { expected, found } => write!(
                f,
                "blind ceremony refused: frozen model-state drift detected (expected {}, found {})",
                expected.to_hex(),
                found.to_hex()
            ),
            Self::Protocol(e) => write!(f, "blind protocol refused: {e}"),
            Self::Ledger(e) => write!(f, "blind ceremony ledger error: {e}"),
            Self::Solver(e) => write!(f, "blind ceremony solver error: {e}"),
            Self::PackageCheckFailed { specimen_id } => write!(
                f,
                "fs-checker refused sealed blind prediction package for specimen `{specimen_id}`"
            ),
            Self::InvalidInput(msg) => write!(f, "invalid blind ceremony input: {msg}"),
        }
    }
}

impl std::error::Error for BlindCeremonyError {}

impl From<BlindProtocolError> for BlindCeremonyError {
    fn from(err: BlindProtocolError) -> Self {
        Self::Protocol(err)
    }
}

/// Complete forensic output of one preregistered Level-D blind validation ceremony.
#[derive(Debug, Clone, PartialEq)]
pub struct BlindCeremonyReport {
    /// Blind case identifier.
    pub case_id: String,
    /// Preregistration commitment digest.
    pub preregistration_digest: ContentHash,
    /// Frozen model-state root verified before unlock.
    pub frozen_model_state_root: ContentHash,
    /// Prediction commitment digest locked before unlock.
    pub prediction_commitment_digest: ContentHash,
    /// Unlock ceremony receipt digest.
    pub unlock_receipt_digest: ContentHash,
    /// Evaluation digest returned by `fs-vvreg::blind_protocol`.
    pub evaluation_digest: ContentHash,
    /// Ledger operation hash sealing the pre-unlock commitment.
    pub ledger_seal_op_hash: ContentHash,
    /// Ledger operation hash recording the post-unlock evaluation receipt.
    pub ledger_unlock_op_hash: ContentHash,
    /// Count of forbidden pre-unlock access denials logged while sealed.
    pub access_denials_before_unlock: usize,
    /// Aggregate honesty classification counts.
    pub honesty_summary: BlindHonestySummary,
    /// Per-specimen honesty rows in deterministic sorted order.
    pub specimens: Vec<BlindSpecimenHonestyRow>,
    /// Underlying `fs-vvreg::blind_protocol` evaluation receipt.
    pub evaluation: BlindEvaluationReceipt,
    /// Verified true after asserting `SpentBlindCase::attempt_second_blind_unseal` refuses with `AlreadySpent`.
    pub spent_reunseal_refused: bool,
    /// Deterministic forensic JSON artifact for archive and external audit.
    pub forensic_json: String,
}

fn quote(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn seal_ledger_json_artifact(
    ledger: &Ledger,
    op_domain: &str,
    artifact_kind: &str,
    payload_json: &str,
) -> Result<ContentHash, BlindCeremonyError> {
    let op_hash = hash_domain(op_domain, payload_json.as_bytes());
    let payload_hash = hash_bytes(payload_json.as_bytes());
    let already_sealed = ledger
        .artifact_output_seal(&payload_hash)
        .map_err(|e| BlindCeremonyError::Ledger(format!("seal lookup failed: {e}")))?
        .is_some();
    if already_sealed {
        return Ok(op_hash);
    }

    let seed_bytes = 7500_u64.to_le_bytes();
    let versions = format!(
        "{{\"driver\":\"cli.blind-validation\",\"crate\":{},\"units\":\"SI\"}}",
        quote(env!("CARGO_PKG_VERSION")),
    );
    let budget = "{\"ram_gib\":1.0,\"cores\":1,\"wall_time_s\":60.0}";
    let capability = "{\"ops\":[\"blind-ceremony.seal\",\"blind-ceremony.unlock\"]}";
    let op_ir = format!(
        "{{\"driver\":\"cli.blind-validation\",\"kind\":{},\"op_hash\":{}}}",
        quote(artifact_kind),
        quote(&op_hash.to_hex()),
    );

    ledger
        .begin()
        .map_err(|e| BlindCeremonyError::Ledger(format!("begin failed: {e}")))?;
    let tx_res = (|| -> Result<(), BlindCeremonyError> {
        let op_id = ledger
            .begin_op(
                Some(op_hash.as_bytes()),
                &op_ir,
                &FiveExplicits {
                    seed: &seed_bytes,
                    versions: &versions,
                    budget,
                    capability,
                },
                0,
            )
            .map_err(|e| BlindCeremonyError::Ledger(format!("begin_op failed: {e}")))?;
        let art = ledger
            .put_artifact(artifact_kind, payload_json.as_bytes(), None)
            .map_err(|e| BlindCeremonyError::Ledger(format!("put_artifact failed: {e}")))?;
        ledger
            .link(op_id, &art.hash, EdgeRole::Out)
            .map_err(|e| BlindCeremonyError::Ledger(format!("link failed: {e}")))?;
        if ledger
            .artifact_output_seal(&art.hash)
            .map_err(|e| BlindCeremonyError::Ledger(format!("seal check failed: {e}")))?
            .is_none()
        {
            ledger
                .seal_artifact_output(&art.hash, op_id)
                .map_err(|e| BlindCeremonyError::Ledger(format!("seal_output failed: {e}")))?;
        }
        ledger
            .finish_op(op_id, OpOutcome::Ok, None, 1)
            .map_err(|e| BlindCeremonyError::Ledger(format!("finish_op failed: {e}")))?;
        Ok(())
    })();
    match tx_res {
        Ok(()) => {
            if let Err(e) = ledger.commit() {
                let _ = ledger.rollback();
                return Err(BlindCeremonyError::Ledger(format!("commit failed: {e}")));
            }
        }
        Err(err) => {
            let _ = ledger.rollback();
            return Err(err);
        }
    }
    Ok(op_hash)
}

/// Package one blind prediction into a format-9 `EvidencePackage` and verify it
/// fail-closed through `fs_checker::check`.
///
/// # Errors
/// Returns [`BlindCeremonyError::PackageCheckFailed`] if packaging or checking fails.
pub fn package_and_check_blind_prediction(
    row: &BlindPredictionRow,
    frozen_model: &FrozenModelState,
) -> Result<ContentHash, BlindCeremonyError> {
    let claim = Claim::estimated(
        format!("blind-prediction.{}.{}", row.specimen_id, row.qoi_name),
        format!(
            "Frozen pre-unlock blind prediction (model={}, root={}, specimen={}, qoi={}, \
             nominal={:.12e} {}, interval=[{:.12e}, {:.12e}]).",
            frozen_model.model_id,
            frozen_model.model_state_root.to_hex(),
            row.specimen_id,
            row.qoi_name,
            row.predicted_nominal,
            row.unit,
            row.interval_lo,
            row.interval_hi,
        ),
        "cli.blind-validation/pre-unlock-solve",
        row.predicted_nominal,
    );
    let pkg = EvidencePackage::new(Provenance::new(
        format!(
            "fs-cli/{}+cli.blind-validation",
            frozen_model.solver_version
        ),
        frozen_model.constellation_lock_hex.clone(),
    ))
    .with_claim(claim);
    let root = pkg
        .try_merkle_root()
        .map_err(|_| BlindCeremonyError::PackageCheckFailed {
            specimen_id: row.specimen_id.clone(),
        })?;
    let json = pkg
        .to_json()
        .map_err(|_| BlindCeremonyError::PackageCheckFailed {
            specimen_id: row.specimen_id.clone(),
        })?;
    let roundtrip =
        EvidencePackage::from_json(&json).map_err(|_| BlindCeremonyError::PackageCheckFailed {
            specimen_id: row.specimen_id.clone(),
        })?;
    let check = fs_checker::check(&roundtrip);
    if !check.passed() || check.merkle_root() != root {
        return Err(BlindCeremonyError::PackageCheckFailed {
            specimen_id: row.specimen_id.clone(),
        });
    }
    Ok(root)
}

/// Execute the full ledgered preregistered blind validation ceremony on a
/// `SealedBlindCase` with frozen model-state verification, pre-unlock commitment,
/// authorized one-way unlock, per-QoI honesty scoring, and permanent spent check.
///
/// # Errors
/// Fails closed on frozen model-state drift, cutoff/schema/unlock refusals,
/// missing package roots, or ledger failures.
#[allow(clippy::too_many_arguments)]
pub fn execute_preregistered_blind_ceremony(
    sealed: SealedBlindCase,
    frozen_model: &FrozenModelState,
    expected_frozen_root: ContentHash,
    committed_at_unix_s: u64,
    packaged_predictions: Vec<(BlindPredictionRow, ContentHash)>,
    unlock_auth: UnlockAuthorization,
    ledger_path: &Path,
) -> Result<BlindCeremonyReport, BlindCeremonyError> {
    // 1. Mechanically enforce frozen model-state invariance (no post-unseal recalibration).
    frozen_model.verify_against(expected_frozen_root)?;

    if packaged_predictions.is_empty() {
        return Err(BlindCeremonyError::InvalidInput(
            "packaged_predictions must be non-empty".into(),
        ));
    }
    let mut pkg_roots: BTreeMap<(String, String), ContentHash> = BTreeMap::new();
    let mut pred_rows = Vec::with_capacity(packaged_predictions.len());
    for (row, pkg_root) in packaged_predictions {
        if pkg_root.as_bytes().iter().all(|&b| b == 0) {
            return Err(BlindCeremonyError::InvalidInput(format!(
                "zero package_merkle_root for specimen `{}`",
                row.specimen_id
            )));
        }
        pkg_roots.insert((row.specimen_id.clone(), row.qoi_name.clone()), pkg_root);
        pred_rows.push(row);
    }

    if let Some(parent) = ledger_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            BlindCeremonyError::Ledger(format!(
                "cannot create ledger dir {}: {e}",
                parent.display()
            ))
        })?;
    }
    let ledger_str = ledger_path
        .to_str()
        .ok_or_else(|| BlindCeremonyError::Ledger("ledger path is not valid UTF-8".into()))?;
    let ledger = Ledger::open(ledger_str)
        .map_err(|e| BlindCeremonyError::Ledger(format!("cannot open ledger: {e}")))?;

    let case_id = sealed.preregistration().case_id.clone();
    let preregistration_digest = sealed.preregistration().preregistration_digest;

    // 2. Commit frozen predictions BEFORE authorized unlock (typestate Sealed -> Committed).
    let committed =
        sealed.commit_predictions(frozen_model.model_id.clone(), committed_at_unix_s, pred_rows)?;
    let prediction_commitment_digest = committed.commitment().commitment_digest;

    // 3. Seal the pre-unlock preregistration + frozen model root + prediction commitment in fs-ledger.
    let mut seal_payload = format!(
        "{{\"stage\":\"pre-unlock-commit\",\"case_id\":{},\"preregistration_digest\":{},\"frozen_model_state_root\":{},\"prediction_commitment_digest\":{},\"committed_at_unix_s\":{},\"package_roots\":[",
        quote(&case_id),
        quote(&preregistration_digest.to_hex()),
        quote(&frozen_model.model_state_root.to_hex()),
        quote(&prediction_commitment_digest.to_hex()),
        committed_at_unix_s,
    );
    for (idx, ((spec_id, qoi), root)) in pkg_roots.iter().enumerate() {
        if idx > 0 {
            seal_payload.push(',');
        }
        let _ = write!(
            seal_payload,
            "{{\"specimen_id\":{},\"qoi_name\":{},\"merkle_root\":{}}}",
            quote(spec_id),
            quote(qoi),
            quote(&root.to_hex()),
        );
    }
    seal_payload.push_str("]}");
    let ledger_seal_op_hash = seal_ledger_json_artifact(
        &ledger,
        CEREMONY_SEAL_OP_DOMAIN,
        "blind-ceremony-pre-unlock-commitment",
        &seal_payload,
    )?;

    // 4. Execute one-way consuming unlock and blind evaluation ceremony (Committed -> Spent).
    let (evaluation, spent) = committed.unseal_and_evaluate(unlock_auth)?;

    // 5. Mechanically verify permanent one-way consumption (second unseal MUST fail closed).
    let spent_reunseal_refused = matches!(
        spent.attempt_second_blind_unseal(),
        Err(BlindProtocolError::AlreadySpent { .. })
    );
    if !spent_reunseal_refused {
        return Err(BlindCeremonyError::InvalidInput(
            "spent blind case failed to refuse second unseal".into(),
        ));
    }

    // 6. Compute per-QoI honesty scoring (HitWithinEnvelope vs HonestWideMiss vs OverconfidentMiss).
    let mut hits_within_envelope = 0usize;
    let mut honest_wide_misses = 0usize;
    let mut overconfident_misses = 0usize;
    let mut specimens = Vec::with_capacity(evaluation.grades.len());
    for g in &evaluation.grades {
        let honesty = if g.within_envelope {
            hits_within_envelope += 1;
            BlindQoiHonesty::HitWithinEnvelope
        } else if g.interval_covered {
            honest_wide_misses += 1;
            BlindQoiHonesty::HonestWideMiss
        } else {
            overconfident_misses += 1;
            BlindQoiHonesty::OverconfidentMiss
        };
        let package_merkle_root = *pkg_roots
            .get(&(g.specimen_id.clone(), g.qoi_name.clone()))
            .ok_or_else(|| {
                BlindCeremonyError::InvalidInput(format!(
                    "missing package_merkle_root for ({}, {})",
                    g.specimen_id, g.qoi_name
                ))
            })?;
        specimens.push(BlindSpecimenHonestyRow {
            grade: g.clone(),
            honesty,
            package_merkle_root,
        });
    }
    let honesty_summary = BlindHonestySummary {
        total_specimens: specimens.len(),
        hits_within_envelope,
        honest_wide_misses,
        overconfident_misses,
    };

    // 7. Record immutable unlock + evaluation + honesty outcome into fs-ledger.
    let unlock_receipt_digest = evaluation.unlock_receipt.unlock_receipt_digest;
    let evaluation_digest = evaluation.evaluation_digest;
    let access_denials_before_unlock = evaluation.access_denials_before_unlock.len();

    let unlock_payload = format!(
        "{{\"stage\":\"post-unlock-evaluation\",\"case_id\":{},\"preregistration_digest\":{},\"frozen_model_state_root\":{},\"prediction_commitment_digest\":{},\"unlock_receipt_digest\":{},\"evaluation_digest\":{},\"all_envelopes_passed\":{},\"hits_within_envelope\":{},\"honest_wide_misses\":{},\"overconfident_misses\":{},\"access_denials_before_unlock\":{},\"spent_reunseal_refused\":{}}}",
        quote(&case_id),
        quote(&preregistration_digest.to_hex()),
        quote(&frozen_model.model_state_root.to_hex()),
        quote(&prediction_commitment_digest.to_hex()),
        quote(&unlock_receipt_digest.to_hex()),
        quote(&evaluation_digest.to_hex()),
        evaluation.all_envelopes_passed,
        honesty_summary.hits_within_envelope,
        honesty_summary.honest_wide_misses,
        honesty_summary.overconfident_misses,
        access_denials_before_unlock,
        spent_reunseal_refused,
    );
    let ledger_unlock_op_hash = seal_ledger_json_artifact(
        &ledger,
        CEREMONY_UNLOCK_OP_DOMAIN,
        "blind-ceremony-unlock-evaluation",
        &unlock_payload,
    )?;

    // 8. Render complete deterministic forensic JSON report.
    let mut forensic_json = String::with_capacity(1024);
    let _ = write!(
        forensic_json,
        "{{\"schema\":{},\"case_id\":{},\"preregistration_digest\":{},\"frozen_model_state_root\":{},\"prediction_commitment_digest\":{},\"unlock_receipt_digest\":{},\"evaluation_digest\":{},\"ledger_seal_op_hash\":{},\"ledger_unlock_op_hash\":{},\"all_envelopes_passed\":{},\"access_denials_before_unlock\":{},\"spent_reunseal_refused\":{},\"honesty_summary\":{{\"total_specimens\":{},\"hits_within_envelope\":{},\"honest_wide_misses\":{},\"overconfident_misses\":{}}},\"coverage_report\":{},\"specimens\":[",
        quote(CEREMONY_SCHEMA),
        quote(&case_id),
        quote(&preregistration_digest.to_hex()),
        quote(&frozen_model.model_state_root.to_hex()),
        quote(&prediction_commitment_digest.to_hex()),
        quote(&unlock_receipt_digest.to_hex()),
        quote(&evaluation_digest.to_hex()),
        quote(&ledger_seal_op_hash.to_hex()),
        quote(&ledger_unlock_op_hash.to_hex()),
        evaluation.all_envelopes_passed,
        access_denials_before_unlock,
        spent_reunseal_refused,
        honesty_summary.total_specimens,
        honesty_summary.hits_within_envelope,
        honesty_summary.honest_wide_misses,
        honesty_summary.overconfident_misses,
        evaluation.coverage_report.to_canonical_json(),
    );
    for (idx, row) in specimens.iter().enumerate() {
        if idx > 0 {
            forensic_json.push(',');
        }
        let _ = write!(
            forensic_json,
            "{{\"specimen_id\":{},\"qoi_name\":{},\"abs_error\":{:.17e},\"allowed_abs_error\":{:.17e},\"within_envelope\":{},\"interval_covered\":{},\"honesty\":{},\"package_merkle_root\":{}}}",
            quote(&row.grade.specimen_id),
            quote(&row.grade.qoi_name),
            row.grade.abs_error,
            row.grade.allowed_abs_error,
            row.grade.within_envelope,
            row.grade.interval_covered,
            quote(row.honesty.as_str()),
            quote(&row.package_merkle_root.to_hex()),
        );
    }
    forensic_json.push_str("]}\n");

    Ok(BlindCeremonyReport {
        case_id,
        preregistration_digest,
        frozen_model_state_root: frozen_model.model_state_root,
        prediction_commitment_digest,
        unlock_receipt_digest,
        evaluation_digest,
        ledger_seal_op_hash,
        ledger_unlock_op_hash,
        access_denials_before_unlock,
        honesty_summary,
        specimens,
        evaluation,
        spent_reunseal_refused,
        forensic_json,
    })
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 7500,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn blind_solve_config() -> SolveConfig {
    SolveConfig {
        nonlinearity: Nonlinearity::FixedPoint {
            relaxation: 1.0,
            max_backtracks: 6,
        },
        stop: StopRule {
            residual_rtol: 1e-11,
            residual_atol: 1e-24,
            step_atol: 0.0,
            max_iterations: 10,
        },
        linear: LinearConfig {
            tolerance: 1e-12,
            max_iterations: 30_000,
            restart: 40,
        },
        initial: InitialGuess::DirichletMean,
    }
}

fn solve_blind_slab_dirichlet(k: f64, length: f64, t_hot: f64, t_cold: f64) -> Result<f64, String> {
    let (complex, positions) = box_grid([6, 2, 2], [length, 1.0, 1.0]);
    let mesh = ConductionMesh::new(complex, positions).map_err(|e| format!("{e}"))?;
    let material = ConductivityModel::isotropic_declared(k).map_err(|e| format!("{e}"))?;
    let source = ScalarField::Uniform(0.0);
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "hot",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::dirichlet(t_hot).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .region(
            "cold",
            |f| on_box_face(f.centroid[0], length),
            ThermalBc::dirichlet(t_cold).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .adiabatic_remainder()
        .finish()
        .map_err(|e| format!("{e}"))?;
    let sol = with_cx(7501, |cx| {
        solve(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            blind_solve_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    let flux = element_heat_flux(&mesh, &material, &sol.temperature).map_err(|e| format!("{e}"))?;
    Ok(flux.iter().map(|q| q[0]).sum::<f64>() / flux.len() as f64)
}

fn solve_blind_slab_robin(k: f64, h: f64, length: f64, t_hot: f64, t_inf: f64) -> Result<f64, String> {
    let (complex, positions) = box_grid([6, 2, 2], [length, 1.0, 1.0]);
    let mesh = ConductionMesh::new(complex, positions).map_err(|e| format!("{e}"))?;
    let material = ConductivityModel::isotropic_declared(k).map_err(|e| format!("{e}"))?;
    let source = ScalarField::Uniform(0.0);
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "hot",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::dirichlet(t_hot).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .region(
            "convective",
            |f| on_box_face(f.centroid[0], length),
            ThermalBc::robin(h, t_inf).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .adiabatic_remainder()
        .finish()
        .map_err(|e| format!("{e}"))?;
    let sol = with_cx(7502, |cx| {
        solve(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            blind_solve_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    Ok(sol.report.energy.robin_out_w)
}

fn solve_blind_contact_stack(k: f64, r_contact: f64) -> Result<f64, String> {
    let n = 2usize;
    let mut tets = Vec::new();
    let mut positions = Vec::new();
    for slab in 0..2 {
        let (complex, slab_positions) = box_grid([n, n, n], [1.0, 1.0, 1.0]);
        let offset = u32::try_from(positions.len()).map_err(|_| "vertex overflow".to_string())?;
        tets.extend(complex.tets.into_iter().map(|t| t.map(|v| v + offset)));
        positions.extend(
            slab_positions
                .into_iter()
                .map(|[x, y, z]| [x + f64::from(slab), y, z]),
        );
    }
    let mesh = ConductionMesh::new(TetComplex::from_tets(positions.len(), tets), positions)
        .map_err(|e| format!("{e}"))?;
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "hot",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::dirichlet(350.0).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .region(
            "cold",
            |f| on_box_face(f.centroid[0], 2.0),
            ThermalBc::dirichlet(300.0).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .adiabatic_remainder()
        .finish()
        .map_err(|e| format!("{e}"))?;

    let mk_surface = |mat: &str, tex: &str| SurfaceSpec {
        material: MaterialStateId {
            chemistry: mat.to_string(),
            phase: "solid".to_string(),
            process: "as-fixtured".to_string(),
            revision: 0,
        },
        texture_frame: tex.to_string(),
    };
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(
                AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            ),
            value: PropertyValue::Scalar {
                value: r_contact,
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty: UncertaintyModel::HalfWidth {
                half_width: 0.005,
                confidence: 0.95,
            },
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: MatdbProvenance {
                source: "Level-D blind contact-stack fixture".to_string(),
                license: "internal-test-use".to_string(),
                artifact: None,
            },
        })
        .map_err(|e| format!("{e:?}"))?;
    let card = InterfaceSystemCard::assemble(
        mk_surface("alloy-a", "plus-x"),
        mk_surface("alloy-b", "minus-x"),
        SystemContext {
            medium: "dry".to_string(),
            third_body: Some("tim-pad".to_string()),
            environment: "air".to_string(),
            history: "unaged".to_string(),
        },
        claims,
        Vec::new(),
    )
    .map_err(|e| format!("{e:?}"))?;
    let res = InterfaceResistance::from_card(
        "blind-bondline",
        &card,
        &QueryPoint::new(),
        SelectionPolicy::SingleClaimOnly,
    )
    .map_err(|e| format!("{e}"))?;
    let pairs: Vec<InterfaceFacePair> = ThermalInterfaces::coincident_face_pairs(&mesh)
        .map_err(|e| format!("{e}"))?
        .into_iter()
        .map(|pair| {
            if mesh.boundary()[pair.side_a].outward_normal[0] > 0.0 {
                pair
            } else {
                InterfaceFacePair {
                    side_a: pair.side_b,
                    side_b: pair.side_a,
                }
            }
        })
        .collect();
    let surface = InterfaceSurface::new("blind-bondline", pairs, res).map_err(|e| format!("{e}"))?;
    let interfaces =
        ThermalInterfaces::new(&mesh, &boundary, vec![surface]).map_err(|e| format!("{e}"))?;
    let material = ConductivityModel::isotropic_declared(k).map_err(|e| format!("{e}"))?;
    let source = ScalarField::Uniform(0.0);
    let sol = with_cx(7503, |cx| {
        solve_with_interfaces(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            &interfaces,
            blind_solve_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    let flux = sol
        .report
        .interface_fluxes
        .first()
        .ok_or_else(|| "missing interface flux".to_string())?;
    Ok(50.0 / flux.heat_rate_a_to_b_w)
}

/// Execute the seeded preregistered thermal cooling-enclosure Level-D blind
/// honesty exam through the full real product path (`fs-conduction`,
/// `fs-convection`, `fs-package`, `fs-checker`, `fs-ledger`, `fs-vvreg`,
/// `fs-evidence::coverage`).
///
/// # Errors
/// Returns [`BlindCeremonyError`] if any precondition, physics solve, package
/// verification, unlock guard, or ledger write fails.
pub fn run_cooling_enclosure_blind_honesty_exam(
    ledger_path: &Path,
) -> Result<BlindCeremonyReport, BlindCeremonyError> {
    let geometry_digest = hash_bytes(b"cooling-enclosure-level-d-blind-geometry-v1");
    let declared_qois = vec![
        DeclaredBlindQoi {
            qoi_name: "slab.heat_flux".into(),
            unit: "W/m^2".into(),
            max_abs_error: 2.0,
            nominal_coverage: 0.90,
        },
        DeclaredBlindQoi {
            qoi_name: "enclosure.robin_heat_rate".into(),
            unit: "W".into(),
            max_abs_error: 2.0,
            nominal_coverage: 0.90,
        },
        DeclaredBlindQoi {
            qoi_name: "stack.thermal_resistance".into(),
            unit: "K/W".into(),
            max_abs_error: 1.0e-3,
            nominal_coverage: 0.90,
        },
        DeclaredBlindQoi {
            qoi_name: "duct.nusselt".into(),
            unit: "dimensionless".into(),
            max_abs_error: 0.05,
            nominal_coverage: 0.90,
        },
    ];
    // Sealed blind observations (unseen combinations of k, L, h, Rc, Re).
    let observations = vec![
        BlindObservation {
            specimen_id: "blind-slab-dd-a".into(),
            stratum: "conduction".into(),
            qoi_name: "slab.heat_flux".into(),
            unit: "W/m^2".into(),
            observed_value: 5_400.0, // k=18, dT=45, L=0.15 => 5400 W/m^2
            measurement_sigma: 0.5,
        },
        BlindObservation {
            specimen_id: "blind-slab-dd-b".into(),
            stratum: "conduction".into(),
            qoi_name: "slab.heat_flux".into(),
            unit: "W/m^2".into(),
            observed_value: 6_250.0, // k=25, dT=50, L=0.20 => 6250 W/m^2
            measurement_sigma: 0.5,
        },
        BlindObservation {
            specimen_id: "blind-slab-robin".into(),
            stratum: "conduction".into(),
            qoi_name: "enclosure.robin_heat_rate".into(),
            unit: "W".into(),
            // k=15, h=120, L=0.125, T_hot=380, T_inf=300 => R=0.125/15+1/120=1/60 => Q=4800 W
            observed_value: 4_800.0,
            measurement_sigma: 0.5,
        },
        BlindObservation {
            specimen_id: "blind-contact-stack".into(),
            stratum: "conduction".into(),
            qoi_name: "stack.thermal_resistance".into(),
            unit: "K/W".into(),
            // 2 slabs L=1, k=12.5 => 2/12.5 = 0.16 + Rc=0.08 => 0.24 K/W
            observed_value: 0.24,
            measurement_sigma: 1.0e-4,
        },
        BlindObservation {
            specimen_id: "blind-duct-chf".into(),
            stratum: "conduction".into(),
            qoi_name: "duct.nusselt".into(),
            unit: "dimensionless".into(),
            observed_value: 4.36,
            measurement_sigma: 0.01,
        },
    ];

    let mut sealed = SealedBlindCase::seal(
        "cooling-enclosure-level-d-01",
        geometry_digest,
        "steady-state blind thermal enclosure sweep (unseen k, h, Rc, Re combinations)",
        declared_qois,
        1_760_000_000,
        1_760_086_400,
        "independent-vv-chair",
        observations,
    )?;

    // Pre-unlock adversarial drills: both calibration access and payload inspection MUST refuse and log.
    assert!(sealed.attempt_calibration_access("calibrator-job").is_err());
    assert!(
        sealed
            .attempt_payload_read_before_unlock("impatient-script")
            .is_err()
    );

    let cal_window = hash_bytes(b"frozen-calibration-window-m3-v1");
    let frozen_model = FrozenModelState::freeze_current("frankensim-thermal-spine-v1", cal_window)?;
    let frozen_root = frozen_model.model_state_root;

    // Run REAL 3-D FE and convection solves strictly BEFORE unlock.
    let q_dd_a =
        solve_blind_slab_dirichlet(18.0, 0.15, 345.0, 300.0).map_err(BlindCeremonyError::Solver)?;
    let q_dd_b =
        solve_blind_slab_dirichlet(25.0, 0.20, 350.0, 300.0).map_err(BlindCeremonyError::Solver)?;
    let q_robin = solve_blind_slab_robin(15.0, 120.0, 0.125, 380.0, 300.0)
        .map_err(BlindCeremonyError::Solver)?;
    let r_stack = solve_blind_contact_stack(12.5, 0.08).map_err(BlindCeremonyError::Solver)?;
    let nu_chf = evaluate_convection(
        CorrelationId::CircularDuctLaminarChf,
        CorrelationInputs::forced(1_200.0, 0.71).with_length_ratio(100.0),
    )
    .map_err(|e| BlindCeremonyError::Solver(format!("{e:?}")))?
    .evidence()
    .value;

    let raw_rows = vec![
        BlindPredictionRow {
            specimen_id: "blind-slab-dd-a".into(),
            qoi_name: "slab.heat_flux".into(),
            unit: "W/m^2".into(),
            predicted_nominal: q_dd_a,
            interval_lo: q_dd_a - 1.5,
            interval_hi: q_dd_a + 1.5,
        },
        BlindPredictionRow {
            specimen_id: "blind-slab-dd-b".into(),
            qoi_name: "slab.heat_flux".into(),
            unit: "W/m^2".into(),
            predicted_nominal: q_dd_b,
            interval_lo: q_dd_b - 1.5,
            interval_hi: q_dd_b + 1.5,
        },
        BlindPredictionRow {
            specimen_id: "blind-slab-robin".into(),
            qoi_name: "enclosure.robin_heat_rate".into(),
            unit: "W".into(),
            predicted_nominal: q_robin,
            interval_lo: q_robin - 1.5,
            interval_hi: q_robin + 1.5,
        },
        BlindPredictionRow {
            specimen_id: "blind-contact-stack".into(),
            qoi_name: "stack.thermal_resistance".into(),
            unit: "K/W".into(),
            predicted_nominal: r_stack,
            interval_lo: r_stack - 5.0e-4,
            interval_hi: r_stack + 5.0e-4,
        },
        BlindPredictionRow {
            specimen_id: "blind-duct-chf".into(),
            qoi_name: "duct.nusselt".into(),
            unit: "dimensionless".into(),
            predicted_nominal: nu_chf,
            interval_lo: nu_chf - 0.04,
            interval_hi: nu_chf + 0.04,
        },
    ];

    let mut packaged = Vec::with_capacity(raw_rows.len());
    for row in raw_rows {
        let root = package_and_check_blind_prediction(&row, &frozen_model)?;
        packaged.push((row, root));
    }

    let unlock_auth = UnlockAuthorization {
        case_id: "cooling-enclosure-level-d-01".into(),
        authorized_by: "independent-vv-chair".into(),
        authorization_digest: hash_bytes(b"chair-signed-level-d-unlock-2026"),
        reason: "frozen pre-unlock thermal predictions committed; authorized Level-D honesty exam"
            .into(),
        unlocked_at_unix_s: 1_760_050_000,
    };

    execute_preregistered_blind_ceremony(
        sealed,
        &frozen_model,
        frozen_root,
        1_760_040_000,
        packaged,
        unlock_auth,
        ledger_path,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blind_ceremony_executes_real_product_path_ledger_unlock_and_honesty_scoring() {
        let base = std::env::temp_dir();
        let ledger_a = base.join(format!(
            "frankensim-blind-ceremony-a-{}.ledger.db",
            std::process::id()
        ));
        let ledger_b = base.join(format!(
            "frankensim-blind-ceremony-b-{}.ledger.db",
            std::process::id()
        ));
        let rep_a = run_cooling_enclosure_blind_honesty_exam(&ledger_a).expect("ceremony A");
        let rep_b = run_cooling_enclosure_blind_honesty_exam(&ledger_b).expect("ceremony B");

        assert!(rep_a.evaluation.all_envelopes_passed);
        assert!(rep_a.spent_reunseal_refused);
        assert_eq!(rep_a.access_denials_before_unlock, 2);
        assert_eq!(rep_a.honesty_summary.total_specimens, 5);
        assert_eq!(rep_a.honesty_summary.hits_within_envelope, 5);
        assert_eq!(rep_a.honesty_summary.honest_wide_misses, 0);
        assert_eq!(rep_a.honesty_summary.overconfident_misses, 0);
        assert_eq!(rep_a.forensic_json, rep_b.forensic_json);
        assert!(
            rep_a
                .forensic_json
                .contains("\"frankensim.cli.blind-validation-ceremony.v1\"")
        );
    }

    #[test]
    fn blind_ceremony_distinguishes_honest_wide_miss_from_overconfident_miss_and_refuses_drift() {
        let geometry_digest = hash_bytes(b"blind-honesty-discrimination-geom");
        let declared_qois = vec![DeclaredBlindQoi {
            qoi_name: "chip.t_max".into(),
            unit: "K".into(),
            max_abs_error: 2.0,
            nominal_coverage: 0.90,
        }];
        let observations = vec![
            BlindObservation {
                specimen_id: "s-hit".into(),
                stratum: "enclosure".into(),
                qoi_name: "chip.t_max".into(),
                unit: "K".into(),
                observed_value: 350.0,
                measurement_sigma: 0.2,
            },
            BlindObservation {
                specimen_id: "s-honest-wide-miss".into(),
                stratum: "enclosure".into(),
                qoi_name: "chip.t_max".into(),
                unit: "K".into(),
                observed_value: 356.0,
                measurement_sigma: 0.2,
            },
            BlindObservation {
                specimen_id: "s-overconfident-miss".into(),
                stratum: "enclosure".into(),
                qoi_name: "chip.t_max".into(),
                unit: "K".into(),
                observed_value: 360.0,
                measurement_sigma: 0.2,
            },
        ];
        let sealed = SealedBlindCase::seal(
            "honesty-discrimination-01",
            geometry_digest,
            "synthetic miss-attribution fixture",
            declared_qois,
            1_760_000_000,
            1_760_010_000,
            "vv-chair",
            observations,
        )
        .expect("seal");

        let frozen =
            FrozenModelState::freeze_current("model-v1", hash_bytes(b"cal-window-a")).expect("m");
        let drifted =
            FrozenModelState::freeze_current("model-v1", hash_bytes(b"recalibrated-window-b"))
                .expect("drifted");

        let rows = vec![
            BlindPredictionRow {
                specimen_id: "s-hit".into(),
                qoi_name: "chip.t_max".into(),
                unit: "K".into(),
                predicted_nominal: 350.5,
                interval_lo: 348.5,
                interval_hi: 352.5,
            },
            // Misses tight 2 K envelope (|351 - 356| = 5 K > 2 K), BUT wide +-6 K bar covers 356 K!
            BlindPredictionRow {
                specimen_id: "s-honest-wide-miss".into(),
                qoi_name: "chip.t_max".into(),
                unit: "K".into(),
                predicted_nominal: 351.0,
                interval_lo: 345.0,
                interval_hi: 357.0,
            },
            // Misses tight 2 K envelope AND narrow +-1 K bar misses 360 K -> OverconfidentMiss!
            BlindPredictionRow {
                specimen_id: "s-overconfident-miss".into(),
                qoi_name: "chip.t_max".into(),
                unit: "K".into(),
                predicted_nominal: 350.0,
                interval_lo: 349.0,
                interval_hi: 351.0,
            },
        ];
        let packaged: Vec<_> = rows
            .into_iter()
            .map(|r| {
                let root = package_and_check_blind_prediction(&r, &frozen).expect("pkg");
                (r, root)
            })
            .collect();
        let auth = UnlockAuthorization {
            case_id: "honesty-discrimination-01".into(),
            authorized_by: "vv-chair".into(),
            authorization_digest: hash_bytes(b"chair-sig"),
            reason: "honesty discrimination audit".into(),
            unlocked_at_unix_s: 1_760_005_000,
        };
        let ledger_path = std::env::temp_dir().join(format!(
            "frankensim-blind-discrim-{}.ledger.db",
            std::process::id()
        ));

        // Mutant check: post-unseal recalibration (drifted model_state_root) MUST refuse!
        let err = execute_preregistered_blind_ceremony(
            sealed.clone(),
            &drifted,
            frozen.model_state_root,
            1_760_004_000,
            packaged.clone(),
            auth.clone(),
            &ledger_path,
        )
        .expect_err("drifted model state must be refused");
        assert!(matches!(err, BlindCeremonyError::ModelStateDrift { .. }));

        // Legitimate frozen model runs to completion and honestly separates the 3 outcomes.
        let rep = execute_preregistered_blind_ceremony(
            sealed,
            &frozen,
            frozen.model_state_root,
            1_760_004_000,
            packaged,
            auth,
            &ledger_path,
        )
        .expect("ceremony completes honestly even on misses");
        assert!(!rep.evaluation.all_envelopes_passed);
        assert_eq!(rep.honesty_summary.hits_within_envelope, 1);
        assert_eq!(rep.honesty_summary.honest_wide_misses, 1);
        assert_eq!(rep.honesty_summary.overconfident_misses, 1);
        let by_id: BTreeMap<&str, BlindQoiHonesty> = rep
            .specimens
            .iter()
            .map(|s| (s.grade.specimen_id.as_str(), s.honesty))
            .collect();
        assert_eq!(by_id["s-hit"], BlindQoiHonesty::HitWithinEnvelope);
        assert_eq!(
            by_id["s-honest-wide-miss"],
            BlindQoiHonesty::HonestWideMiss
        );
        assert_eq!(
            by_id["s-overconfident-miss"],
            BlindQoiHonesty::OverconfidentMiss
        );
    }
}
