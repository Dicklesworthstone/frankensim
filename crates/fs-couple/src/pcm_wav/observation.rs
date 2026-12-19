//! Pressure observation on a different clock from the mechanics.
//!
//! Mechanics and every event stay on the admitted source clock. Only pressure
//! passes through the existing causal integer decimator; forces, velocities,
//! constitutive laws and state budgets are never filtered or retuned. Delay is
//! retained explicitly. This does not prove convergence of the high-rate model
//! or suppress frequencies already aliased at its own mechanical sample rate.

use super::decimate::Decimator;
use crate::render::{Control, ControlDelta, RenderError, schedule::ScheduledRenderer};

/// Latency-aligned acoustic superposition of independently clocked mechanics.
pub mod ensemble;

/// Shared causal rate conversion of simultaneous physical pressure channels.
pub mod frame_decimation;
pub use frame_decimation::DecimatedFrameRenderer;

/// Fractional-rate, causal observation of original interval-mean channels.
pub mod resample;

/// Settled coherent acoustic fields on an explicit, alias-free output clock.
pub mod harmonic;

/// Retarded moving compact sources sampled from accepted physical histories.
pub mod moving;

/// Causal volume-stress fields, ideal reflected paths and directional PCM.
pub mod quadrupole;

mod policy;
pub use policy::{ObservationError, ObservationPolicy, validate_reaction_medium};

/// A mono pressure producer on its OUTPUT sample clock.
///
/// Admission methods must not advance any state. A failed physical callback
/// can leave a prefix advanced; implementations must then refuse continuation.
/// The stream writer owns cancellation boundaries and the PCM conversion.
pub trait PressureRenderer {
    /// Complete output samples, not internal mechanics steps or filter stages.
    fn samples_rendered(&self) -> u64;
    /// Largest admitted output callback in samples.
    fn max_block_len(&self) -> usize;
    /// Check both the output rate and the producer's healthy state.
    fn validate_sample_rate(&self, sample_rate_hz: u32) -> Result<(), RenderError>;
    /// Check all clocks for a whole request, before its first callback.
    fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError>;
    /// Admit a complete runtime input batch without changing state, clocks,
    /// pending events or logs. Voice/mode indices name the source's own topology.
    /// Producers without a compatible control sink refuse nonempty batches.
    fn validate_controls(&self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        self.validate_sample_count(0)?;
        if !deltas.is_empty() {
            return Err(RenderError::Control {
                what: "this pressure producer does not accept runtime controls",
            });
        }
        Ok(())
    }
    /// Apply inputs at the current physical source boundary without advancing
    /// time or rebuilding state. Refusals leave inputs, pending events and logs
    /// untouched. Existing source schedules retain their declared ordering.
    /// Control admission/logging may allocate outside the pressure callback.
    fn apply_controls(&mut self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        self.validate_sample_count(0)?;
        // Do not infer an input sink from an overridden validator alone.
        if !deltas.is_empty() {
            return Err(RenderError::Control {
                what: "this pressure producer does not accept runtime controls",
            });
        }
        Ok(())
    }
    /// Admit a complete generic [`Control`] batch without changing state, clocks or logs.
    fn validate_generic_controls(&self, controls: &[Control]) -> Result<(), RenderError> {
        self.validate_sample_count(0)?;
        if !controls.is_empty() {
            return Err(RenderError::Control {
                what: "this pressure producer does not accept generic runtime controls",
            });
        }
        Ok(())
    }
    /// Apply generic [`Control`] updates at the current physical source boundary.
    fn apply_generic_controls(&mut self, controls: &[Control]) -> Result<(), RenderError> {
        self.validate_sample_count(0)?;
        if !controls.is_empty() {
            return Err(RenderError::Control {
                what: "this pressure producer does not accept generic runtime controls",
            });
        }
        Ok(())
    }
    /// Produce a complete nonempty pressure callback within the admitted size.
    fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError>;
}

/// Simultaneous pressure channels on ONE output frame clock, interleaved as
/// `[frame_0_channel_0, frame_0_channel_1, ..., frame_1_channel_0, ...]`.
/// Admission is read-only. Callbacks contain complete frames and preserve each
/// channel's physical Pa calibration; the writer never normalizes their gains.
pub trait PressureFrameRenderer {
    fn channel_count(&self) -> usize;
    fn frames_rendered(&self) -> u64;
    fn max_frame_block_len(&self) -> usize;
    fn validate_frame_rate(&self, sample_rate_hz: u32) -> Result<(), RenderError>;
    fn validate_frame_count(&self, frames: u64) -> Result<(), RenderError>;
    fn frame_block(&mut self, output: &mut [f64]) -> Result<(), RenderError>;
}

// Existing mechanics/filter producers share exactly the same frame loop as
// physical arrays. Their mono source clock and callback semantics are intact.
impl<T: PressureRenderer + ?Sized> PressureFrameRenderer for T {
    fn channel_count(&self) -> usize { 1 }
    fn frames_rendered(&self) -> u64 { self.samples_rendered() }
    fn max_frame_block_len(&self) -> usize { self.max_block_len() }
    fn validate_frame_rate(&self, rate: u32) -> Result<(), RenderError> {
        self.validate_sample_rate(rate)
    }
    fn validate_frame_count(&self, frames: u64) -> Result<(), RenderError> {
        self.validate_sample_count(frames)
    }
    fn frame_block(&mut self, output: &mut [f64]) -> Result<(), RenderError> {
        self.block(output)
    }
}

// Type erasure is optional and occurs at composition, never per sample. This
// lets a nonlinear impact observer and a modal/reed renderer share an output
// without forcing either to adopt the other's physical integration scheme.
impl<T: PressureRenderer + ?Sized> PressureRenderer for Box<T> {
    fn samples_rendered(&self) -> u64 { (**self).samples_rendered() }
    fn max_block_len(&self) -> usize { (**self).max_block_len() }
    fn validate_sample_rate(&self, rate: u32) -> Result<(), RenderError> {
        (**self).validate_sample_rate(rate)
    }
    fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError> {
        (**self).validate_sample_count(samples)
    }
    fn validate_controls(&self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        (**self).validate_controls(deltas)
    }
    fn apply_controls(&mut self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        (**self).apply_controls(deltas)
    }
    fn validate_generic_controls(&self, controls: &[Control]) -> Result<(), RenderError> {
        (**self).validate_generic_controls(controls)
    }
    fn apply_generic_controls(&mut self, controls: &[Control]) -> Result<(), RenderError> {
        (**self).apply_generic_controls(controls)
    }
    fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError> {
        (**self).block(output)
    }
}

// Borrow the original physical state when an observation is temporary. This
// changes ownership only: its clocks, admission and callbacks remain the source's.
impl<T: PressureRenderer + ?Sized> PressureRenderer for &mut T {
    fn samples_rendered(&self) -> u64 { (**self).samples_rendered() }
    fn max_block_len(&self) -> usize { (**self).max_block_len() }
    fn validate_sample_rate(&self, rate: u32) -> Result<(), RenderError> {
        (**self).validate_sample_rate(rate)
    }
    fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError> {
        (**self).validate_sample_count(samples)
    }
    fn validate_controls(&self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        (**self).validate_controls(deltas)
    }
    fn apply_controls(&mut self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        (**self).apply_controls(deltas)
    }
    fn validate_generic_controls(&self, controls: &[Control]) -> Result<(), RenderError> {
        (**self).validate_generic_controls(controls)
    }
    fn apply_generic_controls(&mut self, controls: &[Control]) -> Result<(), RenderError> {
        (**self).apply_generic_controls(controls)
    }
    fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError> {
        (**self).block(output)
    }
}

impl PressureRenderer for ScheduledRenderer {
    fn samples_rendered(&self) -> u64 { ScheduledRenderer::samples_rendered(self) }
    fn max_block_len(&self) -> usize { self.context().max_block_len() }
    fn validate_sample_rate(&self, sample_rate_hz: u32) -> Result<(), RenderError> {
        ScheduledRenderer::validate_sample_rate(self, sample_rate_hz)
    }
    fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError> {
        ScheduledRenderer::validate_sample_count(self, samples)
    }
    fn validate_controls(&self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        ScheduledRenderer::validate_controls(self, deltas)
    }
    fn apply_controls(&mut self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        ScheduledRenderer::apply_controls(self, deltas)
    }
    fn validate_generic_controls(&self, controls: &[Control]) -> Result<(), RenderError> {
        ScheduledRenderer::validate_generic_controls(self, controls)
    }
    fn apply_generic_controls(&mut self, controls: &[Control]) -> Result<(), RenderError> {
        ScheduledRenderer::apply_generic_controls(self, controls)
    }
    fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError> {
        ScheduledRenderer::block(self, output)
    }
}

impl PressureRenderer for crate::render::schedule::force::ensemble::EnsembleRenderer {
    fn samples_rendered(&self) -> u64 { Self::samples_rendered(self) }
    fn max_block_len(&self) -> usize { self.renderer().context().max_block_len() }
    fn validate_sample_rate(&self, rate: u32) -> Result<(), RenderError> {
        self.renderer().validate_sample_rate(rate)
    }
    fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError> {
        self.renderer().validate_sample_count(samples)?;
        if samples > self.remaining_samples() {
            return Err(sizing("requested pressure window exceeds the finite ensemble horizon"));
        }
        Ok(())
    }
    fn validate_controls(&self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        Self::validate_controls(self, deltas)
    }
    fn apply_controls(&mut self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        Self::apply_controls(self, deltas)
    }
    fn validate_generic_controls(&self, controls: &[Control]) -> Result<(), RenderError> {
        Self::validate_generic_controls(self, controls)
    }
    fn apply_generic_controls(&mut self, controls: &[Control]) -> Result<(), RenderError> {
        Self::apply_generic_controls(self, controls)
    }
    fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError> {
        Self::block(self, output)
    }
}

/// Immutable observation metadata; a profile is not a physical certificate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecimationInfo {
    /// Actual rate of the already-constructed physical voices [Hz].
    pub mechanics_sample_rate_hz: u32,
    /// Rate of emitted pressure samples [Hz].
    pub output_sample_rate_hz: u32,
    /// Number of mechanics samples per output sample, in 1..=16.
    pub ratio: usize,
    /// Causal group delay, expressed in output samples. It is NOT removed.
    pub delay_output_samples: f64,
    /// Last source-sample index of the first emitted group: ratio - 1.
    pub first_output_source_index: usize,
    /// Fixed coefficient-design identity used by the shared decimator.
    pub filter_profile: &'static str,
}

/// An admitted pressure producer observed through the shared causal decimator.
/// ScheduledRenderer remains the default type for existing callers; nonlinear
/// impact or other physical producers use the SAME filter and streaming path.
///
/// Starts at source sample zero with zero filter history. Constructing a new
/// filter over an already-running source is refused rather than discarding its
/// missing pressure history. Continue by retaining this entire object.
///
/// Only one mechanics group is buffered, independent of duration or callback
/// size. Output errors poison the wrapper because the mechanical group or an
/// earlier output prefix may already have advanced. No rollback of a failed
/// callback, hard-real-time guarantee, or allocation-free voice is inferred.
pub struct DecimatedRenderer<S = ScheduledRenderer> {
    source: S,
    filter: Decimator,
    input: Vec<f64>,
    info: DecimationInfo,
    max_block: usize,
    completed: u64,
    poisoned: bool,
}
impl<S: PressureRenderer> DecimatedRenderer<S> {
    /// Bind an integer output clock to existing mechanics WITHOUT rebuilding it.
    /// Source controls retain their exact source-sample indices, including
    /// assignments between output boundaries. Noninteger ratios and upsampling
    /// refuse. Ratio one delegates the original callback without extra arithmetic.
    pub fn new(source: S, mechanics_sample_rate_hz: u32,
        output_sample_rate_hz: u32, max_block: usize) -> Result<Self, RenderError>
    {
        source.validate_sample_rate(mechanics_sample_rate_hz)?;
        if output_sample_rate_hz == 0 || mechanics_sample_rate_hz % output_sample_rate_hz != 0 {
            return Err(sizing("observation requires a positive integer mechanics/output rate ratio"));
        }
        let ratio = (mechanics_sample_rate_hz / output_sample_rate_hz) as usize;
        if !(1..=16).contains(&ratio) || max_block == 0 || source.max_block_len() == 0 {
            return Err(sizing("observation requires a ratio in 1..=16 and positive callback capacities"));
        }
        if source.samples_rendered() != 0 {
            return Err(sizing("decimation must start at source sample zero with complete filter history"));
        }
        if ratio == 1 && max_block > source.max_block_len() {
            return Err(sizing("bypass output capacity must fit the source callback"));
        }
        let filter = Decimator::new(ratio, 1).map_err(|what| RenderError::Control { what })?;
        let info = DecimationInfo {
            mechanics_sample_rate_hz, output_sample_rate_hz, ratio,
            delay_output_samples: filter.delay_output_frames(), first_output_source_index: ratio - 1,
            filter_profile: if ratio == 1 { "identity" } else { "blackman-harris-integer-decimator-v1" },
        };
        Ok(Self { source, filter, input: vec![0.0; ratio], info, max_block,
            completed: 0, poisoned: false })
    }

    /// Complete observation policy, including uncompensated causal delay.
    #[must_use]
    pub const fn info(&self) -> DecimationInfo { self.info }
    /// Read source state without bypassing the retained observation history.
    #[must_use]
    pub const fn source(&self) -> &S { &self.source }
    /// Number of complete OUTPUT samples. Discard output from a failed callback.
    #[must_use]
    pub const fn samples_rendered(&self) -> u64 { self.completed }
    /// Admitted output callback capacity, independent of the source capacity.
    #[must_use]
    pub const fn max_block_len(&self) -> usize { self.max_block }
    /// No rate conversion is silently selected by a sink.
    pub fn validate_sample_rate(&self, rate: u32) -> Result<(), RenderError> {
        if self.poisoned { return Err(RenderError::Poisoned); }
        self.source.validate_sample_rate(self.info.mechanics_sample_rate_hz)?;
        if rate != self.info.output_sample_rate_hz {
            return Err(sizing("sink rate must match the declared decimated output clock"));
        }
        Ok(())
    }
    /// Admit the complete output request and its expanded mechanical work clock.
    pub fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError> {
        if self.poisoned { return Err(RenderError::Poisoned); }
        self.completed.checked_add(samples).ok_or_else(|| sizing("output sample clock overflow"))?;
        let mechanics = samples.checked_mul(self.info.ratio as u64)
            .ok_or_else(|| sizing("expanded mechanics sample count overflow"))?;
        PressureRenderer::validate_sample_count(&self.source, mechanics)
    }
    /// Validate inputs on the retained mechanical source, without moving either
    /// clock or changing the causal observation history.
    pub fn validate_controls(&self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        if self.poisoned { return Err(RenderError::Poisoned); }
        self.source.validate_controls(deltas)
    }
    /// Apply inputs before the next mechanical sample at this output boundary.
    /// Values and source-local voice indices pass through unchanged. Scheduled
    /// source events retain their ordering; filter state and delay are retained.
    /// A refused input batch does not poison a healthy observation.
    pub fn apply_controls(&mut self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        if self.poisoned { return Err(RenderError::Poisoned); }
        self.source.apply_controls(deltas)
    }
    /// Validate generic [`Control`] inputs on the retained mechanical source.
    pub fn validate_generic_controls(&self, controls: &[Control]) -> Result<(), RenderError> {
        if self.poisoned { return Err(RenderError::Poisoned); }
        self.source.validate_generic_controls(controls)
    }
    /// Apply generic [`Control`] inputs before the next mechanical sample.
    pub fn apply_generic_controls(&mut self, controls: &[Control]) -> Result<(), RenderError> {
        if self.poisoned { return Err(RenderError::Poisoned); }
        self.source.apply_generic_controls(controls)
    }
    /// Convert an exact mechanics horizon without padding, truncation or flushing.
    /// A fractional last output interval refuses, even when no event occurs there.
    pub fn output_samples_for(&self, mechanics_samples: u64) -> Result<u64, RenderError> {
        let ratio = self.info.ratio as u64;
        if mechanics_samples % ratio != 0 {
            return Err(sizing("mechanics horizon must contain complete output intervals; no samples are dropped"));
        }
        let samples = mechanics_samples / ratio;
        self.validate_sample_count(samples)?;
        Ok(samples)
    }
    /// Render one complete output callback. Its internal mechanics groups are
    /// not cancellation boundaries; an enclosing gated stream drains the callback.
    /// No synthetic tail samples are produced and group delay is not compensated.
    pub fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError> {
        if self.poisoned { return Err(RenderError::Poisoned); }
        if output.is_empty() { return Err(RenderError::EmptyBlock); }
        if output.len() > self.max_block { return Err(sizing("output block exceeds decimated callback capacity")); }
        let samples = u64::try_from(output.len()).map_err(|_| sizing("output length exceeds u64"))?;
        self.validate_sample_count(samples)?;
        if self.info.ratio == 1 {
            if let Err(error) = self.source.block(output) {
                self.poisoned = true;
                return Err(error);
            }
        } else {
            let source_capacity = self.source.max_block_len();
            for value in output {
                // A source admitted with --block 1 is still legal. These splits
                // change neither source event times nor mechanical arithmetic.
                for chunk in self.input.chunks_mut(source_capacity) {
                    if let Err(error) = self.source.block(chunk) {
                        self.poisoned = true;
                        return Err(error);
                    }
                }
                match self.filter.preview(&self.input) {
                    Ok(frame) => *value = frame[0],
                    Err(what) => {
                        self.poisoned = true;
                        return Err(RenderError::Control { what });
                    }
                }
                self.filter.commit();
            }
        }
        self.completed += samples;
        Ok(())
    }
}
impl<S: PressureRenderer> PressureRenderer for DecimatedRenderer<S> {
    fn samples_rendered(&self) -> u64 { Self::samples_rendered(self) }
    fn max_block_len(&self) -> usize { Self::max_block_len(self) }
    fn validate_sample_rate(&self, rate: u32) -> Result<(), RenderError> { Self::validate_sample_rate(self, rate) }
    fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError> { Self::validate_sample_count(self, samples) }
    fn validate_controls(&self, deltas: &[ControlDelta]) -> Result<(), RenderError> { Self::validate_controls(self, deltas) }
    fn apply_controls(&mut self, deltas: &[ControlDelta]) -> Result<(), RenderError> { Self::apply_controls(self, deltas) }
    fn validate_generic_controls(&self, controls: &[Control]) -> Result<(), RenderError> { Self::validate_generic_controls(self, controls) }
    fn apply_generic_controls(&mut self, controls: &[Control]) -> Result<(), RenderError> { Self::apply_generic_controls(self, controls) }
    fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError> { Self::block(self, output) }
}
fn sizing(what: &'static str) -> RenderError { RenderError::Sizing { what } }
