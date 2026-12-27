//! Core zero-allocation runtime over a sealed [`System`].

mod checkpoint;
mod history;
pub use checkpoint::RuntimeCheckpoint;
pub(crate) use history::ProbeHistory;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_system::acoustic::AcousticMicrophone;
use fs_system::elements::Motion;
use fs_system::ledger::Sum;
use fs_system::lowering::{Observed, Observer};
use fs_system::{
    BlockPrecision, BlockSolveMode, EventSetConfig, FidelitySelectionPolicy, Ledger, NodeId,
    StepReport, System,
};

/// Declared precision and fidelity-ladder selection for [`AssemblyRuntime`].
///
/// Native and `wasm32` builds instantiate and step the exact same `Component`
/// graph under this configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RuntimeConfig {
    /// Declared block arithmetic precision (`f64`, `f32`, or `mixed`).
    pub precision: BlockPrecision,
    /// Rung selection strategy over each part's declared fidelity ladder.
    pub fidelity_policy: FidelitySelectionPolicy,
}

use crate::descriptor::{
    InputDescriptor, ProbeDescriptor, RuntimeRefusal, SNAPSHOT_DESCRIPTOR_SCHEMA,
    SnapshotDescriptor, inputs_to_json,
};

// A caller can request a smaller interval if a single frame would need more
// work. Accepted substeps remain valid when this bounded runtime call refuses.
const MAX_STEPS_PER_CALL: usize = 4096;

/// Pre-bound interactive input channel for [`AssemblyRuntime::from_system`].
pub struct InputBinding {
    /// Descriptor exported by `inputs()`.
    pub descriptor: InputDescriptor,
    /// Lock-free bit cell read by the kernel source or boundary closure.
    pub cell: Arc<AtomicU64>,
}

/// Reader closure writing one probe's slice directly into the snapshot buffer.
pub type CustomProbeFn = Box<dyn Fn(&System, &mut [f64])>;

/// Pre-bound probe slot for [`AssemblyRuntime::from_system`].
pub struct ProbeBinding {
    /// Descriptor exported by `probes()`.
    pub descriptor: ProbeDescriptor,
    /// Zero-allocation reader populating `out[..descriptor.len]`.
    pub reader: CustomProbeFn,
}

struct InputSlot {
    pending: AtomicU64,
    live: Arc<AtomicU64>,
}

pub(crate) enum ProbeTarget {
    MotionPos(NodeId),
    MotionVel(NodeId),
    ScalarState(NodeId),
    ObserverCell(usize),
    /// Gas pressure, volume or internal energy, in that order.
    ObserverGas(usize, usize),
    ObserverHeatRate(usize),
    ObserverBody(usize, usize),
    /// Rotor thrust [N], aerodynamic torque [N*m], or induced velocity [m/s].
    ObserverRotorLoads(usize, usize),
    /// Frame2d peak axial stress, combined stress, stress ratio, displacement, drift, strain energy.
    ObserverFrame2d(usize, usize),
    AcousticMic(usize),
    Custom(CustomProbeFn),
}

impl ProbeTarget {
    pub(crate) fn temperature(&self, system: &System, observers: &[Observer]) -> Option<f64> {
        match self {
            Self::ScalarState(node) => system.state::<f64>(*node).copied(),
            Self::ObserverCell(index) => match (observers[*index])(system) {
                Some(Observed::Cell(value)) => Some(value),
                Some(Observed::Gas { temperature_k, .. }) => Some(temperature_k),
                Some(Observed::VoxelCht {
                    peak_temperature_k, ..
                }) => Some(peak_temperature_k),
                _ => None,
            },
            _ => None,
        }
    }
}

pub(crate) struct ThermocoupleLag {
    pub(crate) time_constant_s: f64,
    pub(crate) temperature_k: f64,
}

pub(crate) struct ResolvedProbe {
    pub(crate) offset: usize,
    pub(crate) len: usize,
    pub(crate) target: ProbeTarget,
    pub(crate) lag: Option<ThermocoupleLag>,
    /// Delayed, held or multi-rate readout of this probe, when attached.
    pub(crate) history: Option<ProbeHistory>,
}

fn thermocouple_temperature(
    target: &ProbeTarget,
    lag: &ThermocoupleLag,
    system: &System,
    observers: &[Observer],
    dt_s: f64,
) -> Result<f64, RuntimeRefusal> {
    let sample = target
        .temperature(system, observers)
        .filter(|value| value.is_finite())
        .ok_or_else(|| err("thermocouple-step-refused", "step", "invalid temperature"))?;
    // Same endpoint-input, exact first-order update as the CLI probe evaluator.
    let value = lag.temperature_k
        + (1.0 - (-dt_s / lag.time_constant_s).exp()) * (sample - lag.temperature_k);
    if !value.is_finite() {
        return Err(err(
            "thermocouple-step-refused",
            "step",
            "non-finite filtered temperature",
        ));
    }
    Ok(value)
}

fn advance_thermocouples(
    probes: &mut [ResolvedProbe],
    system: &System,
    observers: &[Observer],
    dt_s: f64,
) -> Result<(), RuntimeRefusal> {
    for probe in probes {
        let Some(lag) = &mut probe.lag else {
            continue;
        };
        lag.temperature_k = thermocouple_temperature(&probe.target, lag, system, observers, dt_s)?;
    }
    Ok(())
}

fn propose_thermocouples(
    probes: &[ResolvedProbe],
    system: &System,
    observers: &[Observer],
    dt_s: f64,
) -> Result<Vec<f64>, RuntimeRefusal> {
    // Only guarded steps stage values: a reset may still refuse after this
    // pre-reset observation. No sensor state is published until it succeeds.
    probes
        .iter()
        .filter_map(|probe| probe.lag.as_ref().map(|lag| (&probe.target, lag)))
        .map(|(target, lag)| thermocouple_temperature(target, lag, system, observers, dt_s))
        .collect()
}

fn err(code: &'static str, stage: &'static str, msg: impl Into<String>) -> RuntimeRefusal {
    RuntimeRefusal::new(code, stage, msg)
}

fn next_offset(d: &ProbeDescriptor, off: usize) -> Option<usize> {
    let sh = &d.shape;
    let ok = d.len > 0
        && (sh.is_empty() || sh.iter().try_fold(1usize, |a, &x| a.checked_mul(x)) == Some(d.len));
    ok.then(|| off.checked_add(d.len)).flatten()
}

/// Generic deterministic runtime over a sealed [`System`].
pub struct AssemblyRuntime {
    system: System,
    observers: Vec<Observer>,
    microphones: Vec<AcousticMicrophone>,
    pool: ArenaPool,
    gate: CancelGate,
    stream_key: StreamKey,
    input_descs: Vec<InputDescriptor>,
    input_slots: Vec<InputSlot>,
    descriptor: SnapshotDescriptor,
    probes: Vec<ResolvedProbe>,
    precision: BlockPrecision,
    chosen_rungs: Vec<(String, String)>,
    has_event_guards: bool,
    event_config: Option<EventSetConfig>,
    halted: bool,
    last_refusal: Option<RuntimeRefusal>,
}

impl AssemblyRuntime {
    /// Wrap an already-sealed [`System`] with explicit inputs and probe bindings.
    pub fn from_system(
        assembly: impl Into<String>,
        system: System,
        inputs: Vec<InputBinding>,
        probes: Vec<ProbeBinding>,
        seed: u64,
    ) -> Result<Self, RuntimeRefusal> {
        let (mut input_descs, mut input_cells, mut seen) =
            (Vec::new(), Vec::new(), BTreeSet::new());
        for (i, mut b) in inputs.into_iter().enumerate() {
            let d = &mut b.descriptor;
            let ok = !d.name.trim().is_empty()
                && seen.insert(d.name.clone())
                && d.default_value.is_finite()
                && d.width > 0;
            if !ok {
                return Err(err("invalid-input", "load", format!("bad `{}`", d.name)));
            }
            d.index = i;
            b.cell.store(d.default_value.to_bits(), Ordering::Relaxed);
            input_descs.push(b.descriptor);
            input_cells.push(b.cell);
        }
        let (mut probe_descs, mut resolved, mut off) = (Vec::new(), Vec::new(), 0usize);
        seen.clear();
        for (i, mut b) in probes.into_iter().enumerate() {
            let d = &mut b.descriptor;
            let ok = !d.name.trim().is_empty() && seen.insert(d.name.clone());
            let Some(next) = ok.then(|| next_offset(d, off)).flatten() else {
                return Err(err("invalid-probe", "load", format!("bad `{}`", d.name)));
            };
            (d.index, d.offset) = (i, off);
            let len = d.len;
            probe_descs.push(b.descriptor);
            resolved.push(ResolvedProbe {
                offset: off,
                len,
                target: ProbeTarget::Custom(b.reader),
                lag: None,
                history: None,
            });
            off = next;
        }
        let precision = system
            .block_precisions()
            .first()
            .copied()
            .unwrap_or(BlockPrecision::F64);
        Ok(Self::build(
            assembly.into(),
            system,
            Vec::new(),
            Vec::new(),
            input_descs,
            input_cells,
            probe_descs,
            resolved,
            off,
            seed,
            precision,
            Vec::new(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        assembly: String,
        system: System,
        observers: Vec<Observer>,
        microphones: Vec<AcousticMicrophone>,
        input_descs: Vec<InputDescriptor>,
        input_cells: Vec<Arc<AtomicU64>>,
        probe_descs: Vec<ProbeDescriptor>,
        probes: Vec<ResolvedProbe>,
        total_len: usize,
        seed: u64,
        precision: BlockPrecision,
        chosen_rungs: Vec<(String, String)>,
    ) -> Self {
        let input_slots = input_descs
            .iter()
            .zip(input_cells)
            .map(|(d, live)| InputSlot {
                pending: AtomicU64::new(d.default_value.to_bits()),
                live,
            })
            .collect();
        let has_event_guards = system.has_event_guards();
        Self {
            system,
            observers,
            microphones,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            stream_key: StreamKey {
                seed,
                kernel_id: 119,
                tile: 0,
                iteration: 0,
            },
            input_descs,
            input_slots,
            descriptor: SnapshotDescriptor {
                schema: SNAPSHOT_DESCRIPTOR_SCHEMA.to_owned(),
                assembly,
                total_len,
                probes: probe_descs,
            },
            probes,
            precision,
            chosen_rungs,
            has_event_guards,
            event_config: None,
            halted: false,
            last_refusal: None,
        }
    }

    /// Declared interactive input descriptors.
    #[must_use]
    pub fn inputs(&self) -> &[InputDescriptor] {
        &self.input_descs
    }

    /// Canonical JSON array of interactive input descriptors.
    #[must_use]
    pub fn inputs_json(&self) -> String {
        inputs_to_json(&self.input_descs)
    }

    /// Stage one interactive input value without allocating; latched at the next [`Self::step`].
    pub fn set_input(&self, index: usize, value: f64) -> Result<(), RuntimeRefusal> {
        let slot = self
            .input_slots
            .get(index)
            .ok_or_else(|| err("unknown-input", "input", format!("idx {index}")))?;
        if !value.is_finite() {
            return Err(err("non-finite-input", "input", format!("idx {index}")));
        }
        slot.pending.store(value.to_bits(), Ordering::Relaxed);
        Ok(())
    }

    /// Stage one interactive input by declared name without allocating; latched at the next [`Self::step`].
    pub fn set_input_by_name(&self, name: &str, value: f64) -> Result<(), RuntimeRefusal> {
        let idx = self
            .input_descs
            .iter()
            .position(|d| d.name == name)
            .ok_or_else(|| err("unknown-input", "input", format!("`{name}`")))?;
        self.set_input(idx, value)
    }

    /// Assembly-generated snapshot descriptor.
    #[must_use]
    pub const fn probes(&self) -> &SnapshotDescriptor {
        &self.descriptor
    }

    /// Canonical JSON encoding of [`Self::probes`].
    #[must_use]
    pub fn probes_json(&self) -> String {
        self.descriptor.to_json()
    }

    /// Accepted mechanical step [s] and steps per pressure frame for a
    /// lowered microphone. A pressure field or a custom scalar has no such
    /// clock, even if its descriptor uses the same units.
    #[must_use]
    pub fn microphone_clock(&self, probe_index: usize) -> Option<(f64, usize)> {
        let ProbeTarget::AcousticMic(slot) = &self.probes.get(probe_index)?.target else {
            return None;
        };
        let mic = self.microphones.get(*slot)?;
        Some((mic.mechanics_dt_s(), mic.decimation_ratio()))
    }

    /// Required length of the flat `f64` buffer passed to [`Self::read_probes`].
    #[must_use]
    pub const fn snapshot_len(&self) -> usize {
        self.descriptor.total_len
    }

    /// Configure the kernel's state-guard location and atomic reset driver.
    ///
    /// Required before stepping a system with component-declared guards, such
    /// as impacts, phase fronts or threshold switches. The same limits apply
    /// to [`Self::step`] and [`Self::render_f32`]. Event trials and resets may
    /// allocate inside the kernel; smooth systems retain their existing
    /// allocation-free runtime path. The tolerance bounds event location, not
    /// trajectory error. Invalid limits leave the previous configuration intact.
    /// Lagged thermocouples observe smooth endpoints before instantaneous
    /// resets or heat impulses and publish only after the hybrid step succeeds.
    pub fn set_event_config(&mut self, config: EventSetConfig) -> Result<(), RuntimeRefusal> {
        if !(config.time_tolerance_s.is_finite() && config.time_tolerance_s > 0.0)
            || config.max_bisections == 0
        {
            return Err(err(
                "invalid-event-config",
                "configure",
                "event tolerance must be positive and finite, and max_bisections must be nonzero",
            ));
        }
        self.event_config = Some(config);
        Ok(())
    }

    /// Event-location limits, if explicitly configured by the caller.
    #[must_use]
    pub const fn event_config(&self) -> Option<EventSetConfig> {
        self.event_config
    }

    /// Latch staged inputs and advance the kernel by `dt_s` seconds in deterministic mode.
    ///
    /// Scheduled events and component limits may require several audited kernel
    /// steps. Inputs remain latched throughout the interval; the returned report
    /// sums their work counters. At most 4096 kernel calls, including resets
    /// at the current time, are taken per call. Component-declared guards use
    /// the configured hybrid driver; no guard may be silently skipped.
    /// A refusal retains any already accepted substeps and halts the runtime.
    /// Microphones sample once at the completed interval's endpoint, retaining
    /// their declared uniform sampling rate across internal kernel substeps.
    /// Thermocouple lag advances at every accepted smooth kernel step, using
    /// its endpoint temperature before any instantaneous reset heat arrives.
    /// Probe history channels ([`Self::set_probe_history`]) sample once at the
    /// completed interval's endpoint, after microphones, when a tick is due.
    pub fn step(&mut self, dt_s: f64) -> Result<StepReport, RuntimeRefusal> {
        if self.halted {
            return Err(err("runtime-halted", "step", "runtime halted"));
        }
        if self.has_event_guards && self.event_config.is_none() {
            // A missing setup value is recoverable: no input was latched and
            // no physics or sensor state changed. The caller can configure
            // event limits and retry the same interval.
            return Err(err(
                "event-config-required",
                "step",
                "component state guards require set_event_config before stepping",
            ));
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(self.halt("invalid-dt", format!("dt={dt_s}")));
        }
        let start_s = self.system.time_s();
        let end_s = start_s + dt_s;
        if !(end_s.is_finite() && end_s > start_s) {
            return Err(self.halt(
                "invalid-time-range",
                format!("dt={dt_s} cannot advance the clock from {start_s} s"),
            ));
        }
        for mic in &self.microphones {
            let want = mic.mechanics_dt_s();
            if (dt_s - want).abs() > 1.0e-9 * want {
                return Err(self.halt("microphone-dt-mismatch", format!("dt={dt_s} != {want}")));
            }
        }
        for slot in &self.input_slots {
            slot.live
                .store(slot.pending.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        let res = self.pool.scope(|arena| {
            let cx = Cx::new(
                &self.gate,
                arena,
                self.stream_key,
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            // Preserve the ordinary driver's first full-step arithmetic.
            // After a shortened step or instantaneous reset, cap subsequent
            // calls by the absolute endpoint and the compensated clock.
            let mut report: Option<StepReport> = None;
            let mut elapsed_s = Sum::default();
            let mut before_s = start_s;
            for taken in 0..MAX_STEPS_PER_CALL {
                let (next, proposed_lag) = if self.has_event_guards {
                    let config = self
                        .event_config
                        .expect("event limits checked before stepping");
                    let observe = |system: &System, step: &StepReport| {
                        propose_thermocouples(
                            &self.probes,
                            system,
                            &self.observers,
                            step.time_s - before_s,
                        )
                    };
                    let (hybrid, proposed_lag) = if taken == 0 {
                        self.system.step_hybrid_observed(dt_s, config, observe, &cx)
                    } else {
                        self.system
                            .step_hybrid_toward_observed(end_s, dt_s, config, observe, &cx)
                    }
                    .map_err(|e| err("kernel-event-refused", "step", e.to_string()))?;
                    match hybrid.step {
                        Some(step) => (step, proposed_lag),
                        None if hybrid.time_s == before_s => {
                            // A reset at entry is real accepted work without
                            // clock progress. Count it toward the call bound;
                            // lagged sensors must not advance at dt = 0.
                            continue;
                        }
                        None => {
                            return Err(err(
                                "kernel-time-progress",
                                "step",
                                "instantaneous reset changed the clock",
                            ));
                        }
                    }
                } else {
                    let step = if taken == 0 {
                        self.system.step(dt_s, &cx)
                    } else {
                        self.system.step_toward(end_s, dt_s, &cx)
                    }
                    .map_err(|e| err("kernel-step-refused", "step", e.to_string()))?;
                    (step, None)
                };
                if !(next.time_s.is_finite() && next.time_s > before_s) {
                    return Err(err(
                        "kernel-time-progress",
                        "step",
                        "accepted kernel step made no finite clock progress",
                    ));
                }
                if let Some(proposed) = proposed_lag {
                    // The reset and its thermal routing have now succeeded.
                    // Publish the lag from the preceding smooth interval only.
                    for (lag, temperature_k) in self
                        .probes
                        .iter_mut()
                        .filter_map(|probe| probe.lag.as_mut())
                        .zip(proposed?)
                    {
                        lag.temperature_k = temperature_k;
                    }
                } else {
                    advance_thermocouples(
                        &mut self.probes,
                        &self.system,
                        &self.observers,
                        next.time_s - before_s,
                    )?;
                }
                elapsed_s.add(next.dt_s);
                match &mut report {
                    Some(total) => {
                        total.dt_s = elapsed_s.value();
                        total.time_s = next.time_s;
                        total.iterations = total.iterations.saturating_add(next.iterations);
                        total.shortenings = total.shortenings.saturating_add(next.shortenings);
                        total.unresolved = total.unresolved.saturating_add(next.unresolved);
                    }
                    None => report = Some(next),
                }
                if (taken == 0 && next.dt_s == dt_s) || next.time_s >= end_s {
                    return Ok(report.expect("an accepted step populated the report"));
                }
                before_s = next.time_s;
            }
            Err(err(
                "runtime-step-limit",
                "step",
                "requested interval needs more than 4096 kernel calls; request a smaller interval",
            ))
        });
        let rep = res.map_err(|e: RuntimeRefusal| self.halt(e.code, e.message))?;
        // The decimator consumes uniformly spaced endpoint velocities, not
        // every internal solver step. A refused partial interval feeds none.
        for mic in &mut self.microphones {
            if let Err(why) = mic.advance(&self.system) {
                return Err(self.halt("microphone-step-refused", why.to_owned()));
            }
        }
        if let Err(why) = self.sample_probe_histories() {
            return Err(self.halt("probe-history-refused", why));
        }
        Ok(rep)
    }

    /// Fill `buffer[..snapshot_len()]` with current probe values without allocating.
    pub fn read_probes(&self, buffer: &mut [f64]) -> Result<usize, RuntimeRefusal> {
        let need = self.descriptor.total_len;
        if buffer.len() < need {
            return Err(err("short-buffer", "probe", format!("need {need}")));
        }
        for p in &self.probes {
            self.eval_probe(p, &mut buffer[p.offset..p.offset + p.len]);
        }
        Ok(need)
    }

    /// AudioWorklet-friendly block render into `out` (`f32`).
    ///
    /// The smooth runtime path allocates nothing; configured hybrid event
    /// location and resets may allocate inside the kernel.
    ///
    /// Use [`Self::microphone_clock`] for a microphone. To inspect a held
    /// reading between pressure frames, use [`Self::step`] and [`Self::read_probes`].
    ///
    /// On any refusal, halts cleanly, fills remaining frames with `0.0`, and queues
    /// the refusal for [`Self::take_refusal`]. Returns rendered frame count.
    pub fn render_f32(
        &mut self,
        probe_index: usize,
        dt_s: f64,
        substeps: usize,
        out: &mut [f32],
    ) -> usize {
        let bad_dt = !(dt_s.is_finite() && dt_s > 0.0);
        let bad_pr = self.probes.get(probe_index).is_none_or(|p| p.len != 1);
        if self.halted || bad_dt || substeps == 0 || bad_pr {
            if !self.halted {
                self.halt(
                    if bad_dt {
                        "invalid-dt"
                    } else {
                        "invalid-render"
                    },
                    format!("dt={dt_s} sub={substeps} p={probe_index}"),
                );
            }
            out.fill(0.0);
            return 0;
        }
        if let Some((dt, ratio)) = self.microphone_clock(probe_index)
            && substeps != ratio
            && (dt_s - dt).abs() <= 1.0e-9 * dt
        {
            self.halt(
                "microphone-substeps-mismatch",
                format!("probe {probe_index} needs {ratio} steps per frame, got {substeps}"),
            );
            out.fill(0.0);
            return 0;
        }
        let mut slot = [0.0_f64; 1];
        for i in 0..out.len() {
            for _ in 0..substeps {
                if let Err(refusal) = self.step(dt_s) {
                    if !self.halted {
                        self.halt(refusal.code, refusal.message);
                    }
                    out[i..].fill(0.0);
                    return i;
                }
            }
            self.eval_probe(&self.probes[probe_index], &mut slot);
            let sample = slot[0] as f32;
            if !sample.is_finite() {
                self.halt("non-finite-probe", format!("probe {probe_index}"));
                out[i..].fill(0.0);
                return i;
            }
            out[i] = sample;
        }
        out.len()
    }

    /// Borrow the kernel's energy/conservation ledger.
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        self.system.ledger()
    }

    /// Canonical JSON export of the kernel window ledger.
    #[must_use]
    pub fn ledger_json(&self) -> String {
        self.system.ledger().export().canonical_json
    }

    /// Poll and clear the refusal that halted the runtime, reported at most once.
    pub fn take_refusal(&mut self) -> Option<RuntimeRefusal> {
        self.last_refusal.take()
    }

    /// Whether the runtime has halted after a refusal.
    #[must_use]
    pub const fn is_halted(&self) -> bool {
        self.halted
    }

    /// Current accepted simulation time [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.system.time_s()
    }

    /// Total accepted kernel steps.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.system.steps()
    }

    /// Per-block solve modes selected by the sealed kernel.
    #[must_use]
    pub fn block_modes(&self) -> Vec<BlockSolveMode> {
        self.system.block_modes()
    }

    /// Declared arithmetic precision configured for this runtime.
    #[must_use]
    pub const fn precision(&self) -> BlockPrecision {
        self.precision
    }

    /// Per-block arithmetic precisions in kernel execution order.
    #[must_use]
    pub fn block_precisions(&self) -> &[BlockPrecision] {
        self.system.block_precisions()
    }

    /// `(part_name, rung_label)` pairs chosen during lowering.
    #[must_use]
    pub fn chosen_rungs(&self) -> &[(String, String)] {
        &self.chosen_rungs
    }

    fn halt(&mut self, code: &'static str, msg: String) -> RuntimeRefusal {
        let r = err(code, "step", msg);
        self.halted = true;
        self.last_refusal = Some(r.clone());
        r
    }

    fn eval_probe(&self, p: &ResolvedProbe, dst: &mut [f64]) {
        if let Some(history) = &p.history {
            history.read(self.system.time_s(), dst);
            return;
        }
        self.eval_raw(p, dst);
    }

    /// The probe's current value, ignoring any attached history channel.
    fn eval_raw(&self, p: &ResolvedProbe, dst: &mut [f64]) {
        if let Some(lag) = &p.lag {
            dst[0] = lag.temperature_k;
            return;
        }
        match &p.target {
            ProbeTarget::MotionPos(n) => {
                dst[0] = self
                    .system
                    .state::<Motion>(*n)
                    .map_or(f64::NAN, |m| m.position_m);
            }
            ProbeTarget::MotionVel(n) => {
                dst[0] = self
                    .system
                    .state::<Motion>(*n)
                    .map_or(f64::NAN, |m| m.velocity_m_s);
            }
            ProbeTarget::ScalarState(n) => {
                dst[0] = self.system.state::<f64>(*n).copied().unwrap_or(f64::NAN);
            }
            ProbeTarget::ObserverCell(i) => {
                dst[0] = match (self.observers[*i])(&self.system) {
                    Some(Observed::Cell(t)) => t,
                    Some(Observed::Gas { temperature_k, .. }) => temperature_k,
                    Some(Observed::VoxelCht {
                        peak_temperature_k, ..
                    }) => peak_temperature_k,
                    _ => f64::NAN,
                };
            }
            ProbeTarget::ObserverGas(i, field) => {
                dst[0] = match (self.observers[*i])(&self.system) {
                    Some(Observed::Gas {
                        pressure_pa,
                        volume_m3,
                        internal_energy_j,
                        ..
                    }) => [pressure_pa, volume_m3, internal_energy_j][*field],
                    _ => f64::NAN,
                };
            }
            ProbeTarget::ObserverHeatRate(i) => {
                dst[0] = match (self.observers[*i])(&self.system) {
                    Some(Observed::HeatRate(q)) => q,
                    Some(Observed::VoxelCht { base_heat_w, .. }) => base_heat_w,
                    _ => f64::NAN,
                };
            }
            ProbeTarget::ObserverBody(i, c) => {
                dst[0] = match (self.observers[*i])(&self.system) {
                    Some(Observed::Body {
                        velocity_m_s: v,
                        angular_velocity_rad_s: w,
                    }) => [v[0], v[1], v[2], w[0], w[1], w[2]][*c],
                    _ => f64::NAN,
                };
            }
            ProbeTarget::ObserverRotorLoads(i, field) => {
                dst[0] = match (self.observers[*i])(&self.system) {
                    Some(Observed::RotorLoads {
                        thrust_n,
                        torque_nm,
                        induced_velocity_m_s,
                    }) => [thrust_n, torque_nm, induced_velocity_m_s][*field],
                    _ => f64::NAN,
                };
            }
            ProbeTarget::ObserverFrame2d(i, field) => {
                dst[0] = match (self.observers[*i])(&self.system) {
                    Some(Observed::Frame2d {
                        max_axial_stress_pa,
                        max_combined_stress_pa,
                        max_stress_ratio,
                        max_displacement_m,
                        max_drift_ratio,
                        strain_energy_j,
                    }) => [
                        max_axial_stress_pa,
                        max_combined_stress_pa,
                        max_stress_ratio,
                        max_displacement_m,
                        max_drift_ratio,
                        strain_energy_j,
                    ][*field],
                    _ => f64::NAN,
                };
            }
            ProbeTarget::AcousticMic(i) => dst[0] = self.microphones[*i].last_pressure_pa(),
            ProbeTarget::Custom(f) => f(&self.system, dst),
        }
    }
}

#[cfg(test)]
mod hybrid_tests;
