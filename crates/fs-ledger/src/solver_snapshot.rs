//! Caller-pinned solver snapshot v2 reads from the Design Ledger.
//! The ledger owns storage integrity. The executor owns envelope admission,
//! decoding and the final binding to the solver instance.

use std::ops::ControlFlow;

use fs_exec::solver::snapshot_v2::{
    self, HEADER_LEN_V2, PrepareResumeErrorV2, PreparedResume, SnapshotExpectationV2,
    SnapshotLimitsV2, SnapshotV2Error,
};
use fs_exec::solver::{PreparableSolverV2, SolverStateV2};

use crate::{ContentHash, Ledger, LedgerError};

/// Dedicated artifact kind. A v1 solver-state row cannot be resumed here.
pub const SOLVER_SNAPSHOT_V2_ARTIFACT_KIND: &str = "solver-snapshot-v2";
/// Maximum v2 payload size. The fixed envelope header is additional.
pub const MAX_SOLVER_SNAPSHOT_V2_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;

/// The stage and original refusal of a ledger-backed solver preparation.
#[derive(Debug)]
pub enum SolverResumeError {
    /// Artifact lookup, storage shape, size cap or integrity failure.
    Ledger(LedgerError),
    /// Envelope, expected roots, codec, allocation or cancellation failure.
    Snapshot(SnapshotV2Error),
    /// The running solver could not accept the decoded state.
    Prepare(PrepareResumeErrorV2),
}

impl std::fmt::Display for SolverResumeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ledger(error) => error.fmt(f),
            Self::Snapshot(error) => error.fmt(f),
            Self::Prepare(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SolverResumeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            Self::Ledger(error) => error,
            Self::Snapshot(error) => error,
            Self::Prepare(error) => error,
        })
    }
}

impl Ledger {
    /// Prepare a retained v2 snapshot for this solver, without activating it.
    ///
    /// The caller must retain the original expectation independently. The
    /// exact whole-envelope content ID is the ledger's BLAKE3 lookup key.
    /// Neither a bare artifact hash nor an unanchored inspection authorizes
    /// decoding. This read creates no checkpoint receipt or GC root.
    ///
    /// # Errors
    /// Returns the underlying ledger, snapshot or preparation refusal. A
    /// cancelled or incomplete stream never reaches the state codec.
    pub fn prepare_solver_resume_v2<R: PreparableSolverV2>(
        &self,
        solver: &R,
        expected: &SnapshotExpectationV2,
        limits: SnapshotLimitsV2,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedResume<R::State>, SolverResumeError> {
        let artifact = ContentHash(*expected.content_id().as_bytes());
        let bytes = self.read_solver_snapshot_v2(&artifact, limits, &mut cancelled)?;
        let opened = R::State::unseal_v2_expected(&bytes, expected, limits, &mut cancelled)
            .map_err(SolverResumeError::Snapshot)?;
        snapshot_v2::prepare_resume(solver, opened, cancelled).map_err(SolverResumeError::Prepare)
    }

    fn read_solver_snapshot_v2(
        &self,
        artifact: &ContentHash,
        limits: SnapshotLimitsV2,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<u8>, SolverResumeError> {
        use SolverResumeError::{Ledger as Storage, Snapshot};
        if cancelled() {
            return Err(Snapshot(SnapshotV2Error::Cancelled {
                phase: "ledger lookup",
                at: 0,
            }));
        }
        let info = self
            .artifact_info(artifact)
            .map_err(Storage)?
            .ok_or_else(|| {
                Storage(LedgerError::NotFound {
                    what: format!("v2 solver snapshot {artifact}"),
                })
            })?;
        if info.kind != SOLVER_SNAPSHOT_V2_ARTIFACT_KIND {
            return Err(Storage(LedgerError::Invalid {
                field: "artifact.kind".to_owned(),
                problem: format!(
                    "expected {SOLVER_SNAPSHOT_V2_ARTIFACT_KIND}, found {:?}",
                    info.kind
                ),
            }));
        }
        let max_bytes = limits
            .max_payload_bytes()
            .min(MAX_SOLVER_SNAPSHOT_V2_PAYLOAD_BYTES)
            .checked_add(HEADER_LEN_V2 as u64)
            .ok_or(Snapshot(SnapshotV2Error::LengthOverflow))?;
        self.require_artifact_read_limit(artifact, &info, max_bytes)
            .map_err(Storage)?;
        let payload_len = info.len.checked_sub(HEADER_LEN_V2 as u64).ok_or_else(|| {
            Snapshot(SnapshotV2Error::Truncated {
                needed: HEADER_LEN_V2,
                have: usize::try_from(info.len).unwrap_or(usize::MAX),
            })
        })?;
        // A header can straddle physical rows. Admit exactly its fixed prefix
        // before reserving or copying any payload, including a shared tile.
        let mut header = [0; HEADER_LEN_V2];
        let mut filled = 0;
        let mut bytes = Vec::new();
        let mut consume = |tile: &[u8]| {
            if cancelled() {
                return ControlFlow::Break(SnapshotV2Error::Cancelled {
                    phase: "ledger stream",
                    at: bytes.len().max(filled) as u64,
                });
            }
            let mut rest = tile;
            if filled < HEADER_LEN_V2 {
                let take = (HEADER_LEN_V2 - filled).min(tile.len());
                header[filled..filled + take].copy_from_slice(&tile[..take]);
                filled += take;
                if filled < HEADER_LEN_V2 {
                    return ControlFlow::Continue(());
                }
                rest = &tile[take..];
                let plan = match snapshot_v2::preflight_header(&header, limits) {
                    Ok(plan) => plan,
                    Err(error) => return ControlFlow::Break(error),
                };
                if plan.payload_len() != payload_len {
                    return ControlFlow::Break(SnapshotV2Error::LengthMismatch {
                        declared: plan.payload_len(),
                        actual: payload_len,
                    });
                }
                if cancelled() {
                    return ControlFlow::Break(SnapshotV2Error::Cancelled {
                        phase: "ledger payload reservation",
                        at: HEADER_LEN_V2 as u64,
                    });
                }
                if bytes.try_reserve_exact(plan.total_len()).is_err() {
                    return ControlFlow::Break(SnapshotV2Error::AllocationFailed {
                        phase: "ledger envelope",
                        requested: info.len,
                    });
                }
                bytes.extend_from_slice(&header);
            }
            bytes.extend_from_slice(rest);
            ControlFlow::Continue(())
        };
        let tile_len = (limits.hash_poll_bytes() as usize).clamp(1, HEADER_LEN_V2);
        match self
            .read_artifact_chunks_with_info_controlled(artifact, &info, tile_len, &mut consume)
            .map_err(Storage)?
        {
            ControlFlow::Break(error) => Err(Snapshot(error)),
            ControlFlow::Continue(_) => Ok(bytes),
        }
    }
}
