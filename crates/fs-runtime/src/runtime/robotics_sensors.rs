#![forbid(unsafe_code)]
//! Runtime wiring connecting robotics sensor declarations (`fs-scenario::sensor::robotics`)
//! to `fs-control`'s zero-allocation history/delay ring buffers (`HistoryChannelSpec` /
//! `HistoryBuffer`), [`AssemblyRuntime`] probes, cutoff clamping, exact word-level
//! checkpoint/replay, and **outer-only** deterministic Philox noise dispatch.
//!
//! ## Noise Purity Guarantee
//! Recording samples into [`RoboticsSensorBank`] or stepping [`AssemblyRuntime`] **never**
//! invokes [`apply_sensor_noise`]. Raw buffers and [`HistoryBuffer`] rings hold strictly
//! noiseless (cutoff-clamped) physics readouts so changing any sensor's [`SensorNoiseModel`]
//! causes zero bit change in raw sensor history, checkpoints, or physics states.

use fs_control::history::{HistoryBuffer, HistoryChannelSpec, HistoryInterp, HistoryPosition};
use fs_scenario::sensor::robotics::{
    MAX_ROBOTICS_SENSOR_TEXT_BYTES, PhiloxStream, RoboticsSensorSpec, SensorHistoryInterp,
    SensorNoiseModel, SensorNoiseSpec, SensorStage, apply_robotics_cutoff, apply_sensor_noise,
    validate_robotics_sensor_set,
};

use crate::descriptor::{ProbeDescriptor, RuntimeRefusal};
use crate::runtime::AssemblyRuntime;

/// Canonical version tag encoded at the start of [`RoboticsSensorBank::encode_words`].
pub const ROBOTICS_BANK_CHECKPOINT_VERSION: u64 = 1;

fn refusal(code: &'static str, stage: &'static str, message: impl Into<String>) -> RuntimeRefusal {
    RuntimeRefusal::new(code, stage, message)
}

/// Map a pure-data [`SensorHistoryInterp`] from `fs-scenario` to `fs-control`'s [`HistoryInterp`].
#[must_use]
pub const fn map_history_interp(interp: SensorHistoryInterp) -> HistoryInterp {
    match interp {
        SensorHistoryInterp::ZeroOrderHold => HistoryInterp::ZeroOrderHold,
        SensorHistoryInterp::Linear => HistoryInterp::Linear,
        SensorHistoryInterp::CubicHermite => HistoryInterp::CubicHermite,
    }
}

/// Convert `spec.sampling` into a validated [`HistoryChannelSpec`], or `Ok(None)` when
/// the sensor samples instantaneously with no ring buffer.
pub fn history_channel_spec_for(
    spec: &RoboticsSensorSpec,
) -> Result<Option<HistoryChannelSpec>, RuntimeRefusal> {
    spec.validate()
        .map_err(|e| refusal("invalid-robotics-sensor", "configure", e.to_string()))?;
    let Some(sampling) = spec.sampling else {
        return Ok(None);
    };
    HistoryChannelSpec::new(
        spec.dim(),
        sampling.capacity,
        sampling.delay_s,
        sampling.interval_s,
        sampling.phase_s,
        map_history_interp(sampling.interp),
    )
    .map(Some)
    .map_err(|e| refusal("invalid-sensor-history", "configure", e.to_string()))
}

/// Build a canonical [`ProbeDescriptor`] with SI dimensions and unit label for `spec`.
#[must_use]
pub fn probe_descriptor_for(
    spec: &RoboticsSensorSpec,
    target: impl Into<String>,
    index: usize,
    offset: usize,
) -> ProbeDescriptor {
    let len = spec.dim();
    ProbeDescriptor {
        index,
        name: spec.name.clone(),
        kind: "robotics-sensor".to_owned(),
        target: target.into(),
        quantity: spec.kind.label().to_owned(),
        unit: spec.si_unit().to_owned(),
        dims: spec.si_dims(),
        offset,
        len,
        shape: if len == 1 { Vec::new() } else { vec![len] },
    }
}

/// Attach every sensor's optional [`HistoryChannelSpec`] onto matching probes of `runtime`
/// via [`AssemblyRuntime::set_probe_history`].
///
/// Validates all specs and widths before mutating any probe channel on `runtime`.
pub fn attach_robotics_sensor_histories(
    runtime: &mut AssemblyRuntime,
    probe_indices: &[usize],
    specs: &[RoboticsSensorSpec],
) -> Result<Vec<SensorNoiseSpec>, RuntimeRefusal> {
    if probe_indices.len() != specs.len() {
        return Err(refusal(
            "sensor-probe-count-mismatch",
            "configure",
            format!(
                "got {} probe indices for {} sensor specs",
                probe_indices.len(),
                specs.len()
            ),
        ));
    }
    validate_robotics_sensor_set(specs)
        .map_err(|e| refusal("invalid-robotics-sensor-set", "configure", e.to_string()))?;

    let snapshot = runtime.probes();
    let mut channels = Vec::with_capacity(specs.len());
    let mut noise_specs = Vec::with_capacity(specs.len());
    for (&probe_index, spec) in probe_indices.iter().zip(specs) {
        let Some(desc) = snapshot.probes.get(probe_index) else {
            return Err(refusal(
                "unknown-probe",
                "configure",
                format!("probe index {probe_index} out of bounds"),
            ));
        };
        if desc.len != spec.dim() {
            return Err(refusal(
                "sensor-probe-width-mismatch",
                "configure",
                format!(
                    "sensor `{}` dim {} does not match probe `{}` len {}",
                    spec.name,
                    spec.dim(),
                    desc.name,
                    desc.len
                ),
            ));
        }
        channels.push(history_channel_spec_for(spec)?);
        noise_specs.push(spec.noise_spec(desc.offset));
    }

    for (&probe_index, channel) in probe_indices.iter().zip(channels) {
        runtime.set_probe_history(probe_index, channel)?;
    }
    Ok(noise_specs)
}

/// Read `runtime` probes into `out` and apply outer deterministic Philox noise keyed by
/// `(run_id, step, sensor_id)` without mutating `runtime` or any physics/history state.
pub fn read_runtime_probes_noisy(
    runtime: &AssemblyRuntime,
    noise_specs: &[SensorNoiseSpec],
    run_id: u64,
    step: u64,
    out: &mut [f64],
) -> Result<usize, RuntimeRefusal> {
    let written = runtime.read_probes(out)?;
    let mut stream = PhiloxStream::new(run_id, step);
    apply_sensor_noise(&mut out[..written], noise_specs, &mut stream)
        .map_err(|e| refusal("sensor-noise-refused", "probe", e.to_string()))?;
    Ok(written)
}

/// Exact in-memory checkpoint for [`RoboticsSensorBank`], capturing noiseless raw buffers
/// and every [`HistoryBuffer`] (including exact double-double sampling phase and ring slots).
#[derive(Debug, Clone, PartialEq)]
pub struct RoboticsSensorBankCheckpoint {
    words: Vec<u64>,
}

impl RoboticsSensorBankCheckpoint {
    /// Borrow the canonical `u64` word image (stable for bitwise replay checks).
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }
}

struct BankChannel {
    spec: RoboticsSensorSpec,
    offset: usize,
    dim: usize,
    history: Option<HistoryBuffer>,
    sample_count: u64,
}

/// Zero-allocation runtime sensor bank wiring per-sensor cutoff clamping, `.8`
/// [`HistoryBuffer`] periodic sampling and transport delay (e.g. 200 Hz IMU under
/// a 1 kHz torque loop), exact checkpoint/replay, and outer-only noise metadata dispatch.
pub struct RoboticsSensorBank {
    channels: Vec<BankChannel>,
    noise_specs: Vec<SensorNoiseSpec>,
    raw_buffer: Vec<f64>,
    scratch: Vec<f64>,
    last_time_s: f64,
}

impl RoboticsSensorBank {
    /// Construct a bank initialized with `initial_raw` at `t0_s`.
    ///
    /// Cutoff clamping is applied to `initial_raw`; **no noise is ever sampled here**.
    /// Any history channel whose sampling tick is due at `t0_s` consumes that tick with
    /// the initial sample (matching `AssemblyRuntime::set_probe_history`).
    pub fn new(
        specs: Vec<RoboticsSensorSpec>,
        t0_s: f64,
        initial_raw: &[f64],
    ) -> Result<Self, RuntimeRefusal> {
        if !t0_s.is_finite() {
            return Err(refusal(
                "non-finite-time",
                "configure",
                "initial time t0_s must be finite",
            ));
        }
        let total_dim = validate_robotics_sensor_set(&specs)
            .map_err(|e| refusal("invalid-robotics-sensor-set", "configure", e.to_string()))?;
        if initial_raw.len() != total_dim {
            return Err(refusal(
                "initial-raw-width",
                "configure",
                format!("expected {total_dim} scalars, got {}", initial_raw.len()),
            ));
        }
        if initial_raw.iter().any(|x| !x.is_finite()) {
            return Err(refusal(
                "non-finite-sample",
                "configure",
                "initial_raw contains NaN or infinity",
            ));
        }

        let mut raw_buffer = initial_raw.to_vec();
        let mut channels = Vec::with_capacity(specs.len());
        let mut noise_specs = Vec::with_capacity(specs.len());
        let mut offset = 0usize;
        let mut max_dim = 0usize;

        for spec in specs {
            let dim = spec.dim();
            max_dim = max_dim.max(dim);
            let slice = &mut raw_buffer[offset..offset + dim];
            apply_robotics_cutoff(slice, spec.kind, spec.cutoff);
            let history = match history_channel_spec_for(&spec)? {
                None => None,
                Some(hspec) => {
                    let mut buf = HistoryBuffer::new(hspec, t0_s, slice)
                        .map_err(|e| refusal("sensor-history-init", "configure", e.to_string()))?;
                    if buf.is_due(t0_s) {
                        buf.advance_tick(t0_s).map_err(|e| {
                            refusal("sensor-history-tick", "configure", e.to_string())
                        })?;
                    }
                    Some(buf)
                }
            };
            noise_specs.push(spec.noise_spec(offset));
            channels.push(BankChannel {
                spec,
                offset,
                dim,
                history,
                sample_count: 1,
            });
            offset += dim;
        }

        Ok(Self {
            channels,
            noise_specs,
            raw_buffer,
            scratch: vec![0.0; max_dim],
            last_time_s: t0_s,
        })
    }

    /// Number of declared sensor channels.
    #[must_use]
    pub fn sensor_count(&self) -> usize {
        self.channels.len()
    }

    /// Total scalar width of the flat observation buffer.
    #[must_use]
    pub fn total_dim(&self) -> usize {
        self.raw_buffer.len()
    }

    /// Offset `(start, dim)` of sensor `index` in the flat readout vector.
    #[must_use]
    pub fn sensor_slice_range(&self, index: usize) -> Option<(usize, usize)> {
        self.channels.get(index).map(|c| (c.offset, c.dim))
    }

    /// Pure-metadata sensor spec for channel `index`.
    #[must_use]
    pub fn spec(&self, index: usize) -> Option<&RoboticsSensorSpec> {
        self.channels.get(index).map(|c| &c.spec)
    }

    /// Borrow all outer-only [`SensorNoiseSpec`] entries.
    #[must_use]
    pub fn noise_specs(&self) -> &[SensorNoiseSpec] {
        &self.noise_specs
    }

    /// Borrow the underlying [`HistoryBuffer`] for sensor `index`, if attached.
    #[must_use]
    pub fn history(&self, index: usize) -> Option<&HistoryBuffer> {
        self.channels.get(index).and_then(|c| c.history.as_ref())
    }

    /// Cumulative number of samples accepted into channel `index` (including `t0_s`).
    #[must_use]
    pub fn sample_count(&self, index: usize) -> Option<u64> {
        self.channels.get(index).map(|c| c.sample_count)
    }

    /// Latest cutoff-clamped **noiseless** raw buffer.
    #[must_use]
    pub fn raw_values(&self) -> &[f64] {
        &self.raw_buffer
    }

    /// Update the pure-metadata [`SensorNoiseModel`] of channel `index`.
    ///
    /// Mutates **only** outer noise metadata; `raw_values()`, every [`HistoryBuffer`],
    /// and [`Self::checkpoint`] remain 100% bitwise unchanged.
    pub fn set_noise_model(
        &mut self,
        index: usize,
        model: SensorNoiseModel,
        source: impl Into<String>,
    ) -> Result<(), RuntimeRefusal> {
        model
            .validate()
            .map_err(|e| refusal("invalid-noise-model", "configure", e.to_string()))?;
        let source = source.into();
        if source.len() > MAX_ROBOTICS_SENSOR_TEXT_BYTES {
            return Err(refusal(
                "invalid-noise-model",
                "configure",
                "noise_source exceeds MAX_ROBOTICS_SENSOR_TEXT_BYTES",
            ));
        }
        let ch = self.channels.get_mut(index).ok_or_else(|| {
            refusal(
                "unknown-sensor",
                "configure",
                format!("sensor index {index} out of bounds"),
            )
        })?;
        ch.spec.noise = model;
        ch.spec.noise_source = source;
        self.noise_specs[index] = ch.spec.noise_spec(ch.offset);
        Ok(())
    }

    /// Record one sensor's raw physics reading at `t_s` without allocating or sampling noise.
    ///
    /// Applies `cutoff` and, when a [`HistoryBuffer`] is attached, inserts into the ring
    /// **only** if a sampling tick is due (`buffer.is_due(t_s)`). Returns `Ok(true)` if a
    /// new sample was committed to the history (or immediately for unbuffered sensors),
    /// and `Ok(false)` if held between periodic ticks.
    pub fn record_sensor(
        &mut self,
        index: usize,
        t_s: f64,
        raw_values: &[f64],
    ) -> Result<bool, RuntimeRefusal> {
        if !t_s.is_finite() {
            return Err(refusal("non-finite-time", "step", "t_s must be finite"));
        }
        let Some(ch) = self.channels.get_mut(index) else {
            return Err(refusal(
                "unknown-sensor",
                "step",
                format!("sensor index {index} out of bounds"),
            ));
        };
        if raw_values.len() != ch.dim {
            return Err(refusal(
                "sensor-width-mismatch",
                "step",
                format!(
                    "sensor `{}` expects {} values, got {}",
                    ch.spec.name,
                    ch.dim,
                    raw_values.len()
                ),
            ));
        }
        if raw_values.iter().any(|x| !x.is_finite()) {
            return Err(refusal(
                "non-finite-sample",
                "step",
                format!(
                    "sensor `{}` received non-finite value at {t_s} s",
                    ch.spec.name
                ),
            ));
        }
        let clamped = &mut self.scratch[..ch.dim];
        clamped.copy_from_slice(raw_values);
        apply_robotics_cutoff(clamped, ch.spec.kind, ch.spec.cutoff);
        let dst = &mut self.raw_buffer[ch.offset..ch.offset + ch.dim];
        dst.copy_from_slice(clamped);
        self.last_time_s = t_s;

        let Some(buf) = &mut ch.history else {
            ch.sample_count = ch.sample_count.saturating_add(1);
            return Ok(true);
        };
        if !buf.is_due(t_s) {
            return Ok(false);
        }
        buf.advance_tick(t_s)
            .and_then(|_| buf.insert(t_s, clamped))
            .map_err(|e| refusal("sensor-history-insert", "step", e.to_string()))?;
        ch.sample_count = ch.sample_count.saturating_add(1);
        Ok(true)
    }

    /// Record all sensors belonging to `stage` from a flat `full_raw` slice (`len == total_dim()`),
    /// returning how many channels committed a sample at `t_s`. Zero allocations; zero noise.
    pub fn record_stage(
        &mut self,
        stage: SensorStage,
        t_s: f64,
        full_raw: &[f64],
    ) -> Result<usize, RuntimeRefusal> {
        if full_raw.len() != self.raw_buffer.len() {
            return Err(refusal(
                "sensor-buffer-width",
                "step",
                format!(
                    "expected {} scalars, got {}",
                    self.raw_buffer.len(),
                    full_raw.len()
                ),
            ));
        }
        let mut committed = 0usize;
        for idx in 0..self.channels.len() {
            if self.channels[idx].spec.stage() != stage {
                continue;
            }
            let (off, dim) = (self.channels[idx].offset, self.channels[idx].dim);
            if self.record_sensor(idx, t_s, &full_raw[off..off + dim])? {
                committed += 1;
            }
        }
        Ok(committed)
    }

    /// Record every sensor channel across all 3 stages (`Pos`, `Vel`, `Acc`) from `full_raw`.
    /// Zero allocations; zero noise.
    pub fn record_all(&mut self, t_s: f64, full_raw: &[f64]) -> Result<usize, RuntimeRefusal> {
        if full_raw.len() != self.raw_buffer.len() {
            return Err(refusal(
                "sensor-buffer-width",
                "step",
                format!(
                    "expected {} scalars, got {}",
                    self.raw_buffer.len(),
                    full_raw.len()
                ),
            ));
        }
        let mut committed = 0usize;
        for idx in 0..self.channels.len() {
            let (off, dim) = (self.channels[idx].offset, self.channels[idx].dim);
            if self.record_sensor(idx, t_s, &full_raw[off..off + dim])? {
                committed += 1;
            }
        }
        Ok(committed)
    }

    /// Read one sensor's **noiseless** delayed/held value at `now_s` without allocating.
    ///
    /// Returns `Ok(Some(position))` for buffered channels and `Ok(None)` for instantaneous channels.
    pub fn read_sensor_delayed(
        &self,
        index: usize,
        now_s: f64,
        out: &mut [f64],
    ) -> Result<Option<HistoryPosition>, RuntimeRefusal> {
        let Some(ch) = self.channels.get(index) else {
            return Err(refusal(
                "unknown-sensor",
                "probe",
                format!("sensor index {index} out of bounds"),
            ));
        };
        if out.len() < ch.dim {
            return Err(refusal(
                "short-buffer",
                "probe",
                format!("need {}, got {}", ch.dim, out.len()),
            ));
        }
        let dst = &mut out[..ch.dim];
        match &ch.history {
            None => {
                dst.copy_from_slice(&self.raw_buffer[ch.offset..ch.offset + ch.dim]);
                Ok(None)
            }
            Some(buf) => buf
                .read_delayed(now_s, dst)
                .map(Some)
                .map_err(|e| refusal("sensor-history-read", "probe", e.to_string())),
        }
    }

    /// Read all sensors' **noiseless** delayed/held outputs into `out[..total_dim()]` without allocating.
    pub fn read_delayed(&self, now_s: f64, out: &mut [f64]) -> Result<usize, RuntimeRefusal> {
        let need = self.raw_buffer.len();
        if out.len() < need {
            return Err(refusal(
                "short-buffer",
                "probe",
                format!("need {need}, got {}", out.len()),
            ));
        }
        for ch in &self.channels {
            let dst = &mut out[ch.offset..ch.offset + ch.dim];
            match &ch.history {
                None => dst.copy_from_slice(&self.raw_buffer[ch.offset..ch.offset + ch.dim]),
                Some(buf) => {
                    buf.read_delayed(now_s, dst)
                        .map_err(|e| refusal("sensor-history-read", "probe", e.to_string()))?;
                }
            }
        }
        Ok(need)
    }

    /// Explicit outer observation readout: fills `out[..total_dim()]` with [`Self::read_delayed`]
    /// and then applies deterministic Philox observation noise keyed by `(run_id, step, sensor_id)`.
    ///
    /// Never mutates `self.raw_buffer` or any [`HistoryBuffer`].
    pub fn read_delayed_noisy(
        &self,
        now_s: f64,
        run_id: u64,
        step: u64,
        out: &mut [f64],
    ) -> Result<usize, RuntimeRefusal> {
        let written = self.read_delayed(now_s, out)?;
        let mut stream = PhiloxStream::new(run_id, step);
        apply_sensor_noise(&mut out[..written], &self.noise_specs, &mut stream)
            .map_err(|e| refusal("sensor-noise-refused", "probe", e.to_string()))?;
        Ok(written)
    }

    /// Export canonical [`ProbeDescriptor`] entries covering `0..total_dim()`.
    #[must_use]
    pub fn probe_descriptors(&self, target: &str) -> Vec<ProbeDescriptor> {
        self.channels
            .iter()
            .enumerate()
            .map(|(i, ch)| probe_descriptor_for(&ch.spec, target, i, ch.offset))
            .collect()
    }

    /// Encode exact deterministic physics/history state into `u64` words (excludes noise metadata).
    pub fn encode_words(&self, words: &mut Vec<u64>) {
        words.push(ROBOTICS_BANK_CHECKPOINT_VERSION);
        words.push(self.channels.len() as u64);
        words.push(self.raw_buffer.len() as u64);
        words.push(self.last_time_s.to_bits());
        words.extend(self.raw_buffer.iter().map(|x| x.to_bits()));
        for ch in &self.channels {
            words.push(ch.spec.sensor_id);
            words.push(ch.dim as u64);
            words.push(ch.sample_count);
            match &ch.history {
                None => words.push(0),
                Some(buf) => {
                    words.push(1);
                    buf.spec().identity_words(words);
                    buf.encode_words(words);
                }
            }
        }
    }

    /// Capture an exact in-memory checkpoint (atomic replay, excludes outer noise metadata).
    #[must_use]
    pub fn checkpoint(&self) -> RoboticsSensorBankCheckpoint {
        let mut words = Vec::new();
        self.encode_words(&mut words);
        RoboticsSensorBankCheckpoint { words }
    }

    /// Restore an exact checkpoint atomically. On refusal, `self` is left completely untouched.
    pub fn restore(
        &mut self,
        checkpoint: &RoboticsSensorBankCheckpoint,
    ) -> Result<(), RuntimeRefusal> {
        self.decode_words(&checkpoint.words)
    }

    /// Decode and restore state from a canonical `u64` word slice atomically.
    pub fn decode_words(&mut self, words: &[u64]) -> Result<(), RuntimeRefusal> {
        let bad = |msg: &'static str| refusal("invalid-sensor-checkpoint", "restore", msg);
        if words.len() < 4 {
            return Err(bad("checkpoint header truncated"));
        }
        if words[0] != ROBOTICS_BANK_CHECKPOINT_VERSION {
            return Err(bad("unsupported robotics sensor bank checkpoint version"));
        }
        if words[1] != self.channels.len() as u64 || words[2] != self.raw_buffer.len() as u64 {
            return Err(bad("checkpoint shape does not match sensor bank"));
        }
        let last_time_s = f64::from_bits(words[3]);
        if !last_time_s.is_finite() {
            return Err(bad("checkpoint last_time_s is not finite"));
        }
        let mut cursor = 4usize;
        let raw_end = cursor
            .checked_add(self.raw_buffer.len())
            .ok_or_else(|| bad("checkpoint raw length overflow"))?;
        if raw_end > words.len() {
            return Err(bad("checkpoint raw buffer truncated"));
        }
        let mut next_raw = Vec::with_capacity(self.raw_buffer.len());
        for &w in &words[cursor..raw_end] {
            let v = f64::from_bits(w);
            if !v.is_finite() {
                return Err(bad("checkpoint raw buffer contains non-finite value"));
            }
            next_raw.push(v);
        }
        cursor = raw_end;

        let mut next_histories = Vec::with_capacity(self.channels.len());
        let mut next_counts = Vec::with_capacity(self.channels.len());
        let mut expected_id = Vec::with_capacity(6);
        for ch in &self.channels {
            if cursor + 4 > words.len() {
                return Err(bad("checkpoint channel header truncated"));
            }
            if words[cursor] != ch.spec.sensor_id || words[cursor + 1] != ch.dim as u64 {
                return Err(bad("checkpoint sensor identity mismatch"));
            }
            let sample_count = words[cursor + 2];
            let has_hist = words[cursor + 3];
            cursor += 4;
            match (&ch.history, has_hist) {
                (None, 0) => next_histories.push(None),
                (Some(existing), 1) => {
                    expected_id.clear();
                    existing.spec().identity_words(&mut expected_id);
                    let id_end = cursor + expected_id.len();
                    if id_end > words.len() || words[cursor..id_end] != expected_id[..] {
                        return Err(bad("checkpoint history channel spec mismatch"));
                    }
                    cursor = id_end;
                    let state_len = existing.spec().state_words();
                    let state_end = cursor
                        .checked_add(state_len)
                        .ok_or_else(|| bad("checkpoint history length overflow"))?;
                    if state_end > words.len() {
                        return Err(bad("checkpoint history state truncated"));
                    }
                    let decoded =
                        HistoryBuffer::decode_words(*existing.spec(), &words[cursor..state_end])
                            .map_err(|e| {
                                refusal("invalid-sensor-checkpoint", "restore", e.to_string())
                            })?;
                    cursor = state_end;
                    next_histories.push(Some(decoded));
                }
                _ => return Err(bad("checkpoint history presence mismatch")),
            }
            next_counts.push(sample_count);
        }
        if cursor != words.len() {
            return Err(bad("checkpoint contains trailing words"));
        }

        // Commit atomically after full validation.
        self.last_time_s = last_time_s;
        self.raw_buffer.copy_from_slice(&next_raw);
        for ((ch, hist), count) in self
            .channels
            .iter_mut()
            .zip(next_histories)
            .zip(next_counts)
        {
            ch.history = hist;
            ch.sample_count = count;
        }
        Ok(())
    }
}
