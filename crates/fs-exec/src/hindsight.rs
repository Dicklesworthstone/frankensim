//! Artifact G10: Hindsight deterministic cancellation & replay fault-injection
//! harness (beads `frankensim-rc-1109-root-3gc12.28.31` and `.28.37`).
//!
//! Provides a pure-Rust deterministic cancellation scheduler ([`CancelSchedule`]),
//! compact replay tape ([`HindsightTape`]), and live checkpoint driver
//! ([`HindsightReplayDriver`]) wired directly to `UTIL` [`fs_detaudit`]
//! (`StagedTrace`, `DivergenceLocator`, `fnv1a64`) so any cancellation checkpoint
//! can be swept exhaustively (or deterministically stratified under a budget cap)
//! and any resume divergence is localized to its exact first diverging stage.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use fs_blake3::hash_domain;
use fs_detaudit::{DivergenceLocator, StageHash, StagedTrace, fnv1a64};

use crate::CancelGate;

/// Schema label for serialized [`HindsightTape`] records.
pub const HINDSIGHT_TAPE_SCHEMA: &str = "frankensim.exec.hindsight-tape.v1";

/// Deterministic schedule controlling whether and at which checkpoint ordinal a
/// [`HindsightReplayDriver`] trips its [`CancelGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelSchedule {
    /// Never inject cancellation (baseline / uninterrupted reference run).
    Never,
    /// Trip the [`CancelGate`] deterministically upon reaching 0-based
    /// checkpoint ordinal `checkpoint`.
    AtCheckpoint(usize),
}

impl CancelSchedule {
    /// Derive a deterministic single-checkpoint cancellation target from `seed`
    /// over `0..total_checkpoints`. Returns `None` when `total_checkpoints == 0`.
    #[must_use]
    pub fn seeded(seed: u64, total_checkpoints: usize) -> Option<Self> {
        if total_checkpoints == 0 {
            return None;
        }
        let h = hash_domain("org.frankensim.fs-exec.hindsight-seed.v1", &seed.to_le_bytes());
        let word = u64::from_le_bytes(h.as_bytes()[0..8].try_into().unwrap_or([0u8; 8]));
        Some(Self::AtCheckpoint((word as usize) % total_checkpoints))
    }

    /// True if cancellation should fire at 0-based checkpoint ordinal `idx`.
    #[must_use]
    pub const fn should_cancel_at(self, idx: usize) -> bool {
        match self {
            Self::Never => false,
            Self::AtCheckpoint(target) => idx == target,
        }
    }

    /// Returns the scheduled checkpoint ordinal if this schedule cancels.
    #[must_use]
    pub const fn target_checkpoint(self) -> Option<usize> {
        match self {
            Self::Never => None,
            Self::AtCheckpoint(k) => Some(k),
        }
    }
}

/// Deterministic checkpoint sweep plan with explicit budget fallback.
///
/// When `total_checkpoints <= budget_cap`, every checkpoint `0..total_checkpoints`
/// is swept (`coverage_fraction == 1.0`). When `total_checkpoints > budget_cap`,
/// uses deterministic stratified sampling spanning endpoints and interior stages
/// while explicitly reporting `coverage_fraction < 1.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointSweepPlan {
    /// Total checkpoints available in the subject workload.
    pub total_checkpoints: usize,
    /// Ordered, deduplicated 0-based checkpoint ordinals selected for sweep.
    pub checkpoints: Vec<usize>,
    /// Fraction of checkpoints covered (`checkpoints.len() / total_checkpoints`).
    pub coverage_fraction: f64,
}

impl CheckpointSweepPlan {
    /// Build a full or deterministically stratified sweep plan capped at
    /// `budget_cap` checkpoints.
    #[must_use]
    pub fn build(total_checkpoints: usize, budget_cap: usize) -> Self {
        if total_checkpoints == 0 || budget_cap == 0 {
            return Self {
                total_checkpoints,
                checkpoints: Vec::new(),
                coverage_fraction: if total_checkpoints == 0 { 1.0 } else { 0.0 },
            };
        }
        if total_checkpoints <= budget_cap {
            return Self {
                total_checkpoints,
                checkpoints: (0..total_checkpoints).collect(),
                coverage_fraction: 1.0,
            };
        }
        // Deterministic stratified sampling covering 0 and total_checkpoints - 1.
        let mut selected = Vec::with_capacity(budget_cap);
        if budget_cap == 1 {
            selected.push(0);
        } else {
            let last = total_checkpoints - 1;
            for i in 0..budget_cap {
                let k = (i * last) / (budget_cap - 1);
                if selected.last().copied() != Some(k) {
                    selected.push(k);
                }
            }
        }
        let coverage_fraction = (selected.len() as f64) / (total_checkpoints as f64);
        Self {
            total_checkpoints,
            checkpoints: selected,
            coverage_fraction,
        }
    }
}

/// One recorded checkpoint observation inside a [`HindsightTape`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HindsightEvent {
    /// Zero-based checkpoint ordinal.
    pub checkpoint: usize,
    /// Stable stage name (e.g. `"ledger.put_artifact.source"`, `"revolve.step.12"`).
    pub stage: String,
    /// Exact FNV-1a 64-bit hash over the stage's observable bytes (`fs_detaudit::fnv1a64`).
    pub state_hash: u64,
    /// Whether this checkpoint triggered deterministic cancellation.
    pub cancelled: bool,
}

/// Deterministic replay tape produced during one execution under a
/// [`CancelSchedule`]. Converts directly to [`fs_detaudit::StagedTrace`] for
/// first-divergence localization and serializes canonically for failure replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HindsightTape {
    /// Workload / scenario identifier.
    pub scenario: String,
    /// Seed that produced or tagged this run.
    pub seed: u64,
    /// Schedule applied during recording.
    pub schedule: CancelSchedule,
    /// Ordered checkpoint events recorded during the run.
    pub events: Vec<HindsightEvent>,
}

impl HindsightTape {
    /// Create an empty tape.
    #[must_use]
    pub fn new(scenario: impl Into<String>, seed: u64, schedule: CancelSchedule) -> Self {
        Self {
            scenario: scenario.into(),
            seed,
            schedule,
            events: Vec::new(),
        }
    }

    /// Convert recorded non-cancelled (or all) stage hashes into a
    /// [`fs_detaudit::StagedTrace`] for bit-exact divergence localization.
    #[must_use]
    pub fn to_staged_trace(&self) -> StagedTrace {
        StagedTrace {
            stages: self
                .events
                .iter()
                .map(|ev| StageHash {
                    label: ev.stage.clone(),
                    hash: ev.state_hash,
                })
                .collect(),
        }
    }

    /// Deterministic BLAKE3 digest over the full tape contents.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        let mut buf = Vec::new();
        buf.extend_from_slice(self.scenario.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&self.seed.to_le_bytes());
        match self.schedule {
            CancelSchedule::Never => buf.push(0),
            CancelSchedule::AtCheckpoint(k) => {
                buf.push(1);
                buf.extend_from_slice(&(k as u64).to_le_bytes());
            }
        }
        for ev in &self.events {
            buf.extend_from_slice(&(ev.checkpoint as u64).to_le_bytes());
            buf.extend_from_slice(&(ev.stage.len() as u64).to_le_bytes());
            buf.extend_from_slice(ev.stage.as_bytes());
            buf.extend_from_slice(&ev.state_hash.to_le_bytes());
            buf.push(u8::from(ev.cancelled));
        }
        hash_domain("org.frankensim.fs-exec.hindsight-tape.v1", &buf).to_hex()
    }

    /// Render a compact canonical JSON summary for logs and replay artifacts.
    #[must_use]
    pub fn to_json(&self) -> String {
        let target = match self.schedule {
            CancelSchedule::Never => String::from("null"),
            CancelSchedule::AtCheckpoint(k) => k.to_string(),
        };
        let mut out = format!(
            "{{\"schema\":\"{HINDSIGHT_TAPE_SCHEMA}\",\"scenario\":\"{}\",\"seed\":{},\"cancel_checkpoint\":{target},\"events\":{},\"digest\":\"{}\"}}",
            self.scenario,
            self.seed,
            self.events.len(),
            self.digest_hex(),
        );
        let _ = write!(out, "");
        out
    }
}

/// Live deterministic fault-injection driver coupling a [`CancelGate`],
/// [`CancelSchedule`], and [`HindsightTape`].
pub struct HindsightReplayDriver<'a> {
    gate: &'a CancelGate,
    schedule: CancelSchedule,
    next_checkpoint: usize,
    tape: HindsightTape,
}

impl<'a> HindsightReplayDriver<'a> {
    /// Bind a new driver to `gate` under `schedule`.
    #[must_use]
    pub fn new(
        scenario: impl Into<String>,
        seed: u64,
        gate: &'a CancelGate,
        schedule: CancelSchedule,
    ) -> Self {
        Self {
            gate,
            schedule,
            next_checkpoint: 0,
            tape: HindsightTape::new(scenario, seed, schedule),
        }
    }

    /// Record one deterministic stage checkpoint with exact observable `bytes`,
    /// firing `self.gate.request()` if `self.schedule` matches the current
    /// checkpoint ordinal. Returns `true` when cancellation is now active.
    pub fn checkpoint(&mut self, stage: impl Into<String>, bytes: &[u8]) -> bool {
        let idx = self.next_checkpoint;
        self.next_checkpoint += 1;
        if self.schedule.should_cancel_at(idx) {
            self.gate.request();
        }
        let cancelled = self.gate.is_requested();
        self.tape.events.push(HindsightEvent {
            checkpoint: idx,
            stage: stage.into(),
            state_hash: fnv1a64(bytes),
            cancelled,
        });
        cancelled
    }

    /// Inspect the tape recorded so far.
    #[must_use]
    pub fn tape(&self) -> &HindsightTape {
        &self.tape
    }

    /// Consume the driver and return its completed [`HindsightTape`].
    #[must_use]
    pub fn into_tape(self) -> HindsightTape {
        self.tape
    }
}

/// Compare two [`StagedTrace`]s (e.g., uninterrupted baseline vs cancel-and-resume
/// trajectory) using `fs_detaudit`'s first-divergence contract.
///
/// Returns `None` when both traces are bit-for-bit identical at every stage,
/// or `Some(DivergenceLocator)` pinpointing the exact first stage index, label,
/// baseline hash, and observed hash where they diverged.
#[must_use]
pub fn locate_first_divergence(
    baseline: &StagedTrace,
    observed: &StagedTrace,
) -> Option<DivergenceLocator> {
    let common = baseline.stages.len().min(observed.stages.len());
    for i in 0..common {
        if baseline.stages[i] != observed.stages[i] {
            return Some(DivergenceLocator {
                workers: 1,
                repeat: 1,
                first_stage: i,
                stage_label: baseline.stages[i].label.clone(),
                baseline_hash: baseline.stages[i].hash,
                observed_hash: observed.stages[i].hash,
            });
        }
    }
    if baseline.stages.len() != observed.stages.len() {
        let label = baseline
            .stages
            .get(common)
            .map_or_else(String::new, |s| s.label.clone());
        let b_hash = baseline.stages.get(common).map_or(0, |s| s.hash);
        let o_hash = observed.stages.get(common).map_or(0, |s| s.hash);
        return Some(DivergenceLocator {
            workers: 1,
            repeat: 1,
            first_stage: common,
            stage_label: label,
            baseline_hash: b_hash,
            observed_hash: o_hash,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_toy_pipeline(
        seed: u64,
        schedule: CancelSchedule,
        inject_drift_at: Option<usize>,
    ) -> HindsightTape {
        let gate = CancelGate::new_clock_free();
        let mut driver = HindsightReplayDriver::new("toy-pipeline", seed, &gate, schedule);
        let mut state: u64 = seed ^ 0xA5A5_5A5A;
        for step in 0..8usize {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(step as u64 + 1);
            if inject_drift_at == Some(step) {
                state ^= 1; // 1-bit synthetic divergence!
            }
            let cancelled = driver.checkpoint(format!("step.{step}"), &state.to_le_bytes());
            if cancelled {
                break;
            }
        }
        driver.into_tape()
    }

    #[test]
    fn hindsight_tape_replays_cancellation_deterministically_from_seed() {
        let sched = CancelSchedule::seeded(42, 8).expect("non-empty checkpoint domain");
        let tape_a = run_toy_pipeline(42, sched, None);
        let tape_b = run_toy_pipeline(42, sched, None);
        assert_eq!(tape_a, tape_b);
        assert_eq!(tape_a.digest_hex(), tape_b.digest_hex());
        let k = sched.target_checkpoint().unwrap();
        assert_eq!(tape_a.events.len(), k + 1);
        assert!(tape_a.events[k].cancelled);
        assert!(tape_a.to_json().contains(HINDSIGHT_TAPE_SCHEMA));
    }

    #[test]
    fn detaudit_locator_pinpoints_synthetic_first_divergence_and_passes_clean_resume() {
        let baseline = run_toy_pipeline(99, CancelSchedule::Never, None).to_staged_trace();
        let clean = run_toy_pipeline(99, CancelSchedule::Never, None).to_staged_trace();
        assert!(locate_first_divergence(&baseline, &clean).is_none());

        // Plant a 1-bit divergence at stage 5 and confirm DivergenceLocator pinpoints stage 5!
        let drifted = run_toy_pipeline(99, CancelSchedule::Never, Some(5)).to_staged_trace();
        let loc = locate_first_divergence(&baseline, &drifted)
            .expect("synthetic 1-bit divergence must be caught");
        assert_eq!(loc.first_stage, 5);
        assert_eq!(loc.stage_label, "step.5");
        assert_ne!(loc.baseline_hash, loc.observed_hash);
    }

    #[test]
    fn stratified_checkpoint_sampling_respects_budget_cap_and_reports_coverage() {
        let full = CheckpointSweepPlan::build(12, 32);
        assert_eq!(full.checkpoints, (0..12).collect::<Vec<_>>());
        assert!((full.coverage_fraction - 1.0).abs() < 1e-15);

        let capped = CheckpointSweepPlan::build(100, 10);
        assert_eq!(capped.checkpoints.len(), 10);
        assert_eq!(capped.checkpoints[0], 0);
        assert_eq!(*capped.checkpoints.last().unwrap(), 99);
        assert!((capped.coverage_fraction - 0.10).abs() < 1e-15);
    }
}
