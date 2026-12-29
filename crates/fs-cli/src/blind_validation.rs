//! Two different checks of the cooling solvers:
//!
//! - [`run_cooling_enclosure_code_check`] compares them with exact formulas (code
//!   verification, Level A). `vv-harvest --closed-form-check` runs it.
//! - [`execute_preregistered_blind_ceremony`] is the Level-D driver (bead
//!   `frankensim-extreal-program-f85xj.7.5`): predictions committed before anyone
//!   modelling has seen the measurements. No blind measurements exist in this
//!   repository, so no command runs it.
//!
//! The Level-D driver composes:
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
    BlindEvaluationReceipt, BlindPredictionRow, BlindProtocolError, BlindSpecimenGrade,
    SealedBlindCase, UnlockAuthorization,
};

use crate::push_json_string;

const MODEL_STATE_DOMAIN: &str = "org.frankensim.fs-cli.blind-frozen-model-state.v1";
const CEREMONY_SEAL_OP_DOMAIN: &str = "org.frankensim.fs-cli.blind-ceremony-seal-op.v1";
const CEREMONY_UNLOCK_OP_DOMAIN: &str = "org.frankensim.fs-cli.blind-ceremony-unlock-op.v1";
const CEREMONY_SCHEMA: &str = "frankensim.cli.blind-validation-ceremony.v1";
const CODE_CHECK_OP_DOMAIN: &str = "org.frankensim.fs-cli.cooling-code-check-op.v1";
const CODE_CHECK_SCHEMA: &str = "frankensim.cli.cooling-code-check.v1";
const CODE_CHECK_SCOPE: &str =
    "compares the cooling solvers with exact formulas; no measured enclosure is involved";

/// Which driver seals a ledger artifact, and the operations it may record.
struct LedgerSeal {
    driver: &'static str,
    capability: &'static str,
}

const CEREMONY_SEAL: LedgerSeal = LedgerSeal {
    driver: "cli.blind-validation",
    capability: "{\"ops\":[\"blind-ceremony.seal\",\"blind-ceremony.unlock\"]}",
};
const CODE_CHECK_SEAL: LedgerSeal = LedgerSeal {
    driver: "cli.cooling-code-check",
    capability: "{\"ops\":[\"cooling-code-check.seal\"]}",
};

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

fn open_ledger(path: &Path) -> Result<Ledger, BlindCeremonyError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            BlindCeremonyError::Ledger(format!(
                "cannot create ledger dir {}: {e}",
                parent.display()
            ))
        })?;
    }
    let path = path
        .to_str()
        .ok_or_else(|| BlindCeremonyError::Ledger("ledger path is not valid UTF-8".into()))?;
    Ledger::open(path).map_err(|e| BlindCeremonyError::Ledger(format!("cannot open ledger: {e}")))
}

fn seal_ledger_json_artifact(
    ledger: &Ledger,
    seal: &LedgerSeal,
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
        "{{\"driver\":{},\"crate\":{},\"units\":\"SI\"}}",
        quote(seal.driver),
        quote(env!("CARGO_PKG_VERSION")),
    );
    let budget = "{\"ram_gib\":1.0,\"cores\":1,\"wall_time_s\":60.0}";
    let op_ir = format!(
        "{{\"driver\":{},\"kind\":{},\"op_hash\":{}}}",
        quote(seal.driver),
        quote(artifact_kind),
        quote(&op_hash.to_hex()),
    );

    ledger
        .begin_write()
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
                    capability: seal.capability,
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

    let ledger = open_ledger(ledger_path)?;

    let case_id = sealed.preregistration().case_id.clone();
    let preregistration_digest = sealed.preregistration().preregistration_digest;

    // 2. Commit frozen predictions BEFORE authorized unlock (typestate Sealed -> Committed).
    let committed = sealed.commit_predictions(
        frozen_model.model_id.clone(),
        committed_at_unix_s,
        pred_rows,
    )?;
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
        &CEREMONY_SEAL,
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
        &CEREMONY_SEAL,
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

fn solve_config() -> SolveConfig {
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

fn solve_slab_dirichlet(k: f64, length: f64, t_hot: f64, t_cold: f64) -> Result<f64, String> {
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
            solve_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    let flux = element_heat_flux(&mesh, &material, &sol.temperature).map_err(|e| format!("{e}"))?;
    Ok(flux.iter().map(|q| q[0]).sum::<f64>() / flux.len() as f64)
}

fn solve_slab_robin(k: f64, h: f64, length: f64, t_hot: f64, t_inf: f64) -> Result<f64, String> {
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
            solve_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    Ok(sol.report.energy.robin_out_w)
}

fn solve_contact_stack(k: f64, r_contact: f64) -> Result<f64, String> {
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
                source: "contact resistance chosen for the closed-form check".to_string(),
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
        "bondline",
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
    let surface = InterfaceSurface::new("bondline", pairs, res).map_err(|e| format!("{e}"))?;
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
            solve_config(),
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

/// One cooling result compared with the exact answer for the same inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct ClosedFormRow {
    /// Case name.
    pub case: &'static str,
    /// The exact answer as a formula of the inputs.
    pub formula: &'static str,
    /// Unit of `computed`, `exact` and `tolerance`.
    pub unit: &'static str,
    /// Value from the product code.
    pub computed: f64,
    /// Value of `formula`.
    pub exact: f64,
    /// Largest accepted absolute difference.
    pub tolerance: f64,
}

impl ClosedFormRow {
    /// Whether the code reproduces the exact answer; false for a non-finite result.
    #[must_use]
    pub fn within(&self) -> bool {
        (self.computed - self.exact).abs() <= self.tolerance
    }
}

/// Result of [`run_cooling_enclosure_code_check`].
#[derive(Debug, Clone, PartialEq)]
pub struct CodeCheckReport {
    /// Every comparison made.
    pub rows: Vec<ClosedFormRow>,
    /// What `fs_checker::check` said about the evidence package of these results.
    pub checker_passed: bool,
    /// Merkle root of that package.
    pub package_merkle_root: ContentHash,
    /// Ledger operation that sealed `report_json`.
    pub ledger_op_hash: ContentHash,
    /// Deterministic JSON report.
    pub report_json: String,
}

impl CodeCheckReport {
    /// Number of rows within tolerance.
    #[must_use]
    pub fn rows_within(&self) -> usize {
        self.rows.iter().filter(|row| row.within()).count()
    }

    /// The checker's answer in one word.
    #[must_use]
    pub const fn checker_word(&self) -> &'static str {
        if self.checker_passed {
            "pass"
        } else {
            "refused"
        }
    }
}

/// Compare the cooling solvers with exact answers (code verification, Level A). The
/// answers are formulas evaluated here, so this says whether the code solves its
/// equations, not whether the equations describe a measured enclosure.
///
/// # Errors
/// Returns [`BlindCeremonyError`] if a solve, the packaging or the ledger write fails.
/// A result outside its tolerance is not an error: it is a row that says so.
pub fn run_cooling_enclosure_code_check(
    ledger_path: &Path,
) -> Result<CodeCheckReport, BlindCeremonyError> {
    let solver = BlindCeremonyError::Solver;
    let relative = 1.0e-6;
    let slab = |case, k: f64, length: f64, t_hot: f64, t_cold: f64| {
        let exact = k * (t_hot - t_cold) / length;
        Ok::<_, BlindCeremonyError>(ClosedFormRow {
            case,
            formula: "q = k (T_hot - T_cold) / L",
            unit: "W/m^2",
            computed: solve_slab_dirichlet(k, length, t_hot, t_cold).map_err(solver)?,
            exact,
            tolerance: relative * exact,
        })
    };
    let robin_exact = (380.0 - 300.0) / (0.125 / 15.0 + 1.0 / 120.0);
    let stack_exact = 2.0 / 12.5 + 0.08;
    let nusselt = evaluate_convection(
        CorrelationId::CircularDuctLaminarChf,
        CorrelationInputs::forced(1_200.0, 0.71).with_length_ratio(100.0),
    )
    .map_err(|e| solver(format!("{e:?}")))?
    .evidence()
    .value;
    let rows = vec![
        slab("slab, k = 18, L = 0.15 m", 18.0, 0.15, 345.0, 300.0)?,
        slab("slab, k = 25, L = 0.20 m", 25.0, 0.20, 350.0, 300.0)?,
        ClosedFormRow {
            case: "slab with one convective face",
            formula: "Q = (T_hot - T_inf) / (L/k + 1/h)",
            unit: "W",
            computed: solve_slab_robin(15.0, 120.0, 0.125, 380.0, 300.0).map_err(solver)?,
            exact: robin_exact,
            tolerance: relative * robin_exact,
        },
        ClosedFormRow {
            case: "two slabs with a contact resistance",
            formula: "R = 2 L/k + R_c",
            unit: "K/W",
            computed: solve_contact_stack(12.5, 0.08).map_err(solver)?,
            exact: stack_exact,
            tolerance: relative * stack_exact,
        },
        ClosedFormRow {
            case: "laminar round duct, uniform heat flux (tabulated correlation)",
            formula: "Nu = 48/11",
            unit: "1",
            computed: nusselt,
            exact: 48.0 / 11.0,
            // The correlation table rounds 4.3636 to 4.36.
            tolerance: 0.005,
        },
    ];

    let mut package = EvidencePackage::new(Provenance::new(
        format!(
            "fs-cli/{}+cli.cooling-code-check",
            env!("CARGO_PKG_VERSION")
        ),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex(),
    ));
    for (idx, row) in rows.iter().enumerate() {
        package = package.with_claim(Claim::estimated(
            format!("cooling-code-check.{}", idx + 1),
            format!(
                "{}: computed {:.12e} {}, exact {:.12e} from {}.",
                row.case, row.computed, row.unit, row.exact, row.formula
            ),
            "cli.cooling-code-check/closed-form",
            row.tolerance,
        ));
    }
    let packaging = |e: String| BlindCeremonyError::InvalidInput(format!("evidence package: {e}"));
    let package_merkle_root = package
        .try_merkle_root()
        .map_err(|e| packaging(format!("{e:?}")))?;
    let package_json = package.to_json().map_err(|e| packaging(format!("{e:?}")))?;
    let reread =
        EvidencePackage::from_json(&package_json).map_err(|e| packaging(format!("{e:?}")))?;
    let check = fs_checker::check(&reread);
    let checker_passed = check.passed() && check.merkle_root() == package_merkle_root;

    let mut report = CodeCheckReport {
        rows,
        checker_passed,
        package_merkle_root,
        ledger_op_hash: package_merkle_root,
        report_json: String::new(),
    };
    let mut json = format!(
        "{{\"schema\":{},\"evidence_level\":\"A\",\"scope\":{},\"rows_within\":{},\"rows_total\":{},\"checker\":{},\"package_merkle_root\":{},\"rows\":[",
        quote(CODE_CHECK_SCHEMA),
        quote(CODE_CHECK_SCOPE),
        report.rows_within(),
        report.rows.len(),
        quote(report.checker_word()),
        quote(&package_merkle_root.to_hex()),
    );
    for (idx, row) in report.rows.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"case\":{},\"formula\":{},\"unit\":{},\"computed\":{:.17e},\"exact\":{:.17e},\"tolerance\":{:.17e},\"within\":{}}}",
            quote(row.case),
            quote(row.formula),
            quote(row.unit),
            row.computed,
            row.exact,
            row.tolerance,
            row.within(),
        );
    }
    json.push_str("]}\n");

    let ledger = open_ledger(ledger_path)?;
    report.ledger_op_hash = seal_ledger_json_artifact(
        &ledger,
        &CODE_CHECK_SEAL,
        CODE_CHECK_OP_DOMAIN,
        "cooling-closed-form-check",
        &json,
    )?;
    report.report_json = json;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_vvreg::blind_protocol::{BlindObservationFile, DeclaredBlindQoi};

    #[test]
    fn cooling_code_reproduces_the_closed_forms_and_a_wrong_answer_shows() {
        let ledger = |tag: &str| {
            std::env::temp_dir().join(format!(
                "frankensim-code-check-{tag}-{}.ledger.db",
                std::process::id()
            ))
        };
        let a = run_cooling_enclosure_code_check(&ledger("a")).expect("run A");
        let b = run_cooling_enclosure_code_check(&ledger("b")).expect("run B");
        for row in &a.rows {
            println!(
                "{}: computed {:.12e} exact {:.12e} {} tolerance {:.1e}",
                row.case, row.computed, row.exact, row.unit, row.tolerance
            );
            assert!(row.within(), "{row:?}");
        }
        assert_eq!((a.rows.len(), a.rows_within()), (5, 5));
        assert!(a.checker_passed);
        assert_eq!(a.report_json, b.report_json);
        let lower = a.report_json.to_ascii_lowercase();
        for word in ["blind", "verified", "compliant", "level-d", "safe"] {
            assert!(!lower.contains(word), "report says `{word}`: {lower}");
        }

        let mut wrong = a.rows[0].clone();
        wrong.computed *= 1.001;
        assert!(!wrong.within());
        wrong.computed = f64::NAN;
        assert!(!wrong.within());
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
        // Invented values: this test is about how misses are classified.
        let file = std::env::temp_dir().join(format!(
            "frankensim-blind-discrim-{}.csv",
            std::process::id()
        ));
        std::fs::write(
            &file,
            "# frankensim blind observations v1\n\
             measured_at: nowhere, invented for a unit test\n\
             measured_by: nobody\n\
             withheld_by: nobody\n\
             source: this test\n\
             specimen_id,stratum,qoi_name,unit,observed_value,measurement_sigma\n\
             s-hit,enclosure,chip.t_max,K,350.0,0.2\n\
             s-honest-wide-miss,enclosure,chip.t_max,K,356.0,0.2\n\
             s-overconfident-miss,enclosure,chip.t_max,K,360.0,0.2\n",
        )
        .expect("write observation file");
        let sealed = SealedBlindCase::seal(
            "honesty-discrimination-01",
            geometry_digest,
            "synthetic miss-attribution fixture",
            declared_qois,
            1_760_000_000,
            1_760_010_000,
            "vv-chair",
            BlindObservationFile::read(&file).expect("complete observation file"),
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
        assert_eq!(by_id["s-honest-wide-miss"], BlindQoiHonesty::HonestWideMiss);
        assert_eq!(
            by_id["s-overconfident-miss"],
            BlindQoiHonesty::OverconfidentMiss
        );
    }
}
