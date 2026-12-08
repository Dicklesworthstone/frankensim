//! Reusable accepted-state checkpoints, including runtime-owned inputs and sensors.

use core::fmt;

use super::{AssemblyRuntime, EventSetConfig, ProbeHistory, RuntimeRefusal, err};
use fs_control::history::HistoryBuffer;
use fs_system::Checkpoint;
use fs_system::acoustic::AcousticMicrophone;
use std::sync::atomic::Ordering;

/// A reusable in-memory checkpoint of one [`AssemblyRuntime`].
///
/// Captures the accepted kernel state, clock, ledger and solver history, both
/// pending and latched interactive inputs, thermocouple and microphone history,
/// probe history channels, event limits, and halt/refusal state. Restore it into the same runtime with
/// [`AssemblyRuntime::restore`]; an otherwise identical runtime is still a
/// different instance and refuses the checkpoint without changing anything.
///
/// Capture and restore allocate and belong outside an audio callback. This is
/// not a serialized save for process restart. Mutable external data captured by
/// custom components, boundary closures, or probe readers remains caller-owned;
/// replay requires the same external responses.
pub struct RuntimeCheckpoint {
    kernel: Checkpoint,
    inputs: Vec<(u64, u64)>,
    thermocouples: Vec<Option<f64>>,
    histories: Vec<Option<HistoryBuffer>>,
    microphones: Vec<AcousticMicrophone>,
    event_config: Option<EventSetConfig>,
    halted: bool,
    refusal: Option<RuntimeRefusal>,
}

impl fmt::Debug for RuntimeCheckpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuntimeCheckpoint")
            .field("kernel", &self.kernel)
            .field("inputs", &self.inputs.len())
            .field("probes", &self.thermocouples.len())
            .field("microphones", &self.microphones.len())
            .field("halted", &self.halted)
            .finish_non_exhaustive()
    }
}

impl RuntimeCheckpoint {
    /// Captured accepted simulation time [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.kernel.time_s()
    }

    /// Captured count of accepted kernel steps.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.kernel.steps()
    }

    /// Whether the runtime was halted when captured.
    #[must_use]
    pub const fn is_halted(&self) -> bool {
        self.halted
    }
}

impl AssemblyRuntime {
    /// Capture a reusable checkpoint without changing the runtime.
    ///
    /// Also works after a refusal. A staged input remains staged in the saved
    /// image; capture does not latch it or advance any sensor.
    ///
    /// # Errors
    /// A component state cannot be cloned by its owner.
    pub fn checkpoint(&self) -> Result<RuntimeCheckpoint, RuntimeRefusal> {
        let kernel = self.system.checkpoint().map_err(|error| {
            err(
                "checkpoint-capture-refused",
                "checkpoint",
                error.to_string(),
            )
        })?;
        Ok(RuntimeCheckpoint {
            kernel,
            inputs: self
                .input_slots
                .iter()
                .map(|slot| {
                    (
                        slot.pending.load(Ordering::Relaxed),
                        slot.live.load(Ordering::Relaxed),
                    )
                })
                .collect(),
            thermocouples: self
                .probes
                .iter()
                .map(|probe| probe.lag.as_ref().map(|lag| lag.temperature_k))
                .collect(),
            histories: self
                .probes
                .iter()
                .map(|probe| probe.history.as_ref().map(|h| h.buffer.clone()))
                .collect(),
            microphones: self.microphones.clone(),
            event_config: self.event_config,
            halted: self.halted,
            refusal: self.last_refusal.clone(),
        })
    }

    /// Rewind physics, inputs, sensors and refusal state to a saved checkpoint.
    ///
    /// Probe history channels return to the captured ones, samples included;
    /// a channel attached after the capture is detached.
    ///
    /// The checkpoint is reusable. Restoring a healthy checkpoint recovers a
    /// halted runtime; restoring a halted checkpoint also restores its pending
    /// once-delivered refusal. A failed restore leaves every runtime value
    /// untouched and does not itself halt the runtime.
    ///
    /// # Errors
    /// A checkpoint belongs to another runtime, or its kernel state cannot be
    /// cloned by the component owner.
    pub fn restore(&mut self, checkpoint: &RuntimeCheckpoint) -> Result<(), RuntimeRefusal> {
        // Prepare the runtime-owned allocations before the kernel publishes
        // anything. Its identity check and state cloning are themselves atomic.
        let microphones = checkpoint.microphones.clone();
        let histories: Vec<Option<ProbeHistory>> = checkpoint
            .histories
            .iter()
            .map(|saved| saved.clone().map(ProbeHistory::new))
            .collect();
        let refusal = checkpoint.refusal.clone();
        self.system
            .restore(&checkpoint.kernel)
            .map_err(|error| err("checkpoint-restore-refused", "restore", error.to_string()))?;
        for (slot, &(pending, live)) in self.input_slots.iter().zip(&checkpoint.inputs) {
            slot.pending.store(pending, Ordering::Relaxed);
            slot.live.store(live, Ordering::Relaxed);
        }
        for (probe, temperature) in self.probes.iter_mut().zip(&checkpoint.thermocouples) {
            if let (Some(lag), Some(temperature)) = (&mut probe.lag, temperature) {
                lag.temperature_k = *temperature;
            }
        }
        for (probe, history) in self.probes.iter_mut().zip(histories) {
            probe.history = history;
        }
        self.microphones = microphones;
        self.event_config = checkpoint.event_config;
        self.halted = checkpoint.halted;
        self.last_refusal = refusal;
        Ok(())
    }
}
