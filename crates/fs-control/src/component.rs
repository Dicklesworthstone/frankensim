//! Sampled speed control as a pure Component, with command holds between samples.
//!
//! This adapter delegates the PI, directional torque/power limits and tracking
//! anti-windup to [`SpeedController`]. Its actuator is an ideal torque source:
//! the admitted torque request is the achieved command passed to anti-windup.
//! A real machine's current allocation, voltage limits and thermal policy still
//! belong to their original owners; this adapter does not simulate those.
//!
//! [`DelayedSignalComponent`] places one [`HistoryBuffer`] channel on the
//! kernel: a transport-delayed actuator command or a sampled, held and delayed
//! sensor reading, with its in-flight samples carried in the state codec.

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::dd::Dd;
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortSpec, PortTangent, Proposal, Receipt};

use crate::ControlError;
use crate::hinf::{DiscreteController, HinfSynthesisReport, LoopMargins};
use crate::history::{HistoryBuffer, HistoryChannelSpec, HistoryPosition, same_instant};
use crate::linearize::DenseMat;
use crate::mpc::MpcController;
use crate::speed::{
    ShaftPowerLimits, SpeedCommand, SpeedController, SpeedControllerParameters,
    SpeedControllerState, SpeedDemand,
};

/// Accepted digital state. The PI state and held command are not physical energy.
///
/// A sample is committed with the first accepted plant substep of its period.
/// Further substeps retain that command and do not run the PI again. All fields
/// are part of the Component codec, including the compensated sample phase.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SampledSpeedState {
    pi: SpeedControllerState,
    held_torque_nm: f64,
    phase_s: Dd,
    samples: u64,
}

impl SampledSpeedState {
    /// Start at a sample boundary with an authored initial integral contribution.
    pub fn new(integral_torque_nm: f64) -> Result<Self, ControlError> {
        if !integral_torque_nm.is_finite() {
            return Err(invalid("initial integral torque must be finite"));
        }
        Ok(Self {
            pi: SpeedControllerState { integral_torque_nm },
            ..Self::default()
        })
    }

    /// The accepted integral torque contribution [N m].
    #[must_use]
    pub fn integral_torque_nm(&self) -> f64 {
        self.pi.integral_torque_nm
    }

    /// Command held over the most recently accepted interval [N m].
    #[must_use]
    pub fn held_torque_nm(&self) -> f64 {
        self.held_torque_nm
    }

    /// Number of accepted samples, independent of the plant's substep count.
    #[must_use]
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Time since the last sample [s], zero at a new sample boundary.
    #[must_use]
    pub fn phase_s(&self) -> f64 {
        self.phase_s.to_f64()
    }
}

/// A fixed-period speed controller driving an ideal torque actuator.
///
/// Scalar signal inputs, in order: `reference` [rad/s], `feedforward` [N m],
/// `rotor_speed` [rad/s], `stator_speed` [rad/s]. Output `torque` [N m] can
/// drive a rotational `fs_system::elements::ControlledSource`.
///
/// Measurements must be the plant's accepted start-of-step values, for example
/// the `velocity` signal of a rotational `Mass::publishing`. The work-conjugate
/// mean speed of a power port is a different quantity. No sampling delay or
/// sensor noise is inferred. The control law runs only at sample boundaries;
/// the output is held across smaller plant steps and event retries.
/// The next sample is a step limit, so no accepted step straddles two commands.
/// Proposals remain pure under retries and checkpoint restoration. This adapter
/// supplies no adaptive error chart or time-order claim; generic library callers
/// must establish an appropriate metric and order for adaptive integration.
///
/// The port map is piecewise smooth. Its declared tangent is the active branch's
/// Newton derivative, taking the limited branch at a clipping boundary; it is
/// not a differentiability claim at the switching surface.
#[derive(Debug, Clone)]
pub struct SampledSpeedController {
    controller: SpeedController,
    limits: ShaftPowerLimits,
    ports: [PortSpec; 5],
}

fn invalid(what: &'static str) -> ControlError {
    ControlError::InvalidSample { what }
}

fn poll(cx: &Cx<'_>) -> Result<(), ControlError> {
    cx.checkpoint().map_err(|_| ControlError::Cancelled)
}

/// Whether `phase_s` is a normalized time in `[0, period_s)`.
pub(crate) fn is_sample_phase(phase_s: Dd, period_s: f64) -> bool {
    phase_s.hi.is_finite()
        && phase_s.lo.is_finite()
        && Dd::from_pair(phase_s.hi, phase_s.lo) == phase_s
        && !phase_s.lt(Dd::ZERO)
        && phase_s.lt(Dd::from_f64(period_s))
}

/// Time from `phase_s` to the next sample [s].
pub(crate) fn until_sample(phase_s: Dd, period_s: f64) -> f64 {
    (Dd::from_f64(period_s) - phase_s).to_f64()
}

/// The longest step not above `proposed_s` that does not cross a sample.
pub(crate) fn step_within_sample(phase_s: Dd, period_s: f64, proposed_s: f64) -> f64 {
    let remaining = until_sample(phase_s, period_s);
    let leftover = remaining - proposed_s;
    let resolution = 8.0 * f64::EPSILON * period_s;
    // Honor the caller's strict ceiling without stranding a rounding-sized
    // interval before the sample. Two resolvable shorter steps reach it
    // instead; no extra time is integrated and no sample is taken early.
    if leftover > 0.0 && leftover <= resolution {
        proposed_s.min(0.5 * remaining)
    } else {
        proposed_s.min(remaining)
    }
}

/// The phase after an admitted step of `dt_s`.
pub(crate) fn phase_after(phase_s: Dd, period_s: f64, dt_s: f64) -> Dd {
    // `until_sample` rounds the distance once. Taking that exact returned
    // limit lands on the boundary, without a residual microstep.
    if dt_s == until_sample(phase_s, period_s) {
        Dd::ZERO
    } else {
        phase_s + Dd::from_f64(dt_s)
    }
}

impl SampledSpeedController {
    /// Admit the original sampled law and fixed directional command capabilities.
    pub fn new(
        parameters: SpeedControllerParameters,
        limits: ShaftPowerLimits,
    ) -> Result<Self, ControlError> {
        let controller = SpeedController::new(parameters)?;
        // Use the source owner's admission for all four capabilities.
        controller.demand_controlled(
            &SpeedControllerState::default(),
            [0.0; 2],
            SpeedCommand {
                relative_speed_rad_s: 0.0,
                feedforward_torque_nm: 0.0,
            },
            limits,
            || false,
        )?;
        let input = |name| {
            PortSpec::signal_in(
                StableId::new(name).expect("static control port"),
                NonZeroUsize::MIN,
            )
        };
        Ok(Self {
            controller,
            limits,
            ports: [
                input("reference"),
                input("feedforward"),
                input("rotor_speed"),
                input("stator_speed"),
                PortSpec::signal_out(
                    StableId::new("torque").expect("static control port"),
                    NonZeroUsize::MIN,
                ),
            ],
        })
    }

    fn validate_state(&self, state: &SampledSpeedState) -> Result<(), ControlError> {
        let phase = state.phase_s;
        let period = self.controller.parameters().sample_period_s;
        if !state.pi.integral_torque_nm.is_finite()
            || !state.held_torque_nm.is_finite()
            || state.held_torque_nm > self.limits.positive_torque_limit_nm
            || state.held_torque_nm < -self.limits.negative_torque_limit_nm
            || !is_sample_phase(phase, period)
            || (state.samples == 0 && (phase != Dd::ZERO || state.held_torque_nm != 0.0))
        {
            return Err(invalid("invalid sampled controller state or phase"));
        }
        Ok(())
    }

    fn remaining(&self, state: &SampledSpeedState) -> f64 {
        until_sample(state.phase_s, self.controller.parameters().sample_period_s)
    }

    fn interval(&self, state: &SampledSpeedState, proposed_s: f64) -> f64 {
        let period_s = self.controller.parameters().sample_period_s;
        step_within_sample(state.phase_s, period_s, proposed_s)
    }

    fn validate(
        &self,
        state: &SampledSpeedState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(), ControlError> {
        self.validate_state(state)?;
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 4
            || inputs.iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "positive finite step and four finite control signals required",
            ));
        }
        Ok(())
    }

    fn demand(
        &self,
        state: &SampledSpeedState,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<SpeedDemand, ControlError> {
        self.controller.demand_controlled(
            &state.pi,
            [inputs[2], inputs[3]],
            SpeedCommand {
                relative_speed_rad_s: inputs[0],
                feedforward_torque_nm: inputs[1],
            },
            self.limits,
            || cx.is_cancel_requested(),
        )
    }

    fn gradient(
        &self,
        state: &SampledSpeedState,
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<[f64; 4], ControlError> {
        poll(cx)?;
        self.validate(state, dt_s, inputs)?;
        if dt_s > self.interval(state, dt_s) {
            return Err(invalid("a tangent cannot cross a controller sample"));
        }
        if state.phase_s != Dd::ZERO {
            return Ok([0.0; 4]);
        }
        let demand = self.demand(state, inputs, cx)?;
        let [lower, upper] = demand.torque_bounds_nm;
        let (bound, cap) = if demand.unlimited_torque_nm <= lower {
            (lower, self.limits.negative_torque_limit_nm)
        } else if demand.unlimited_torque_nm >= upper {
            (upper, self.limits.positive_torque_limit_nm)
        } else {
            let parameters = self.controller.parameters();
            let gain = parameters.proportional_gain_nm_s_per_rad
                + parameters.sample_period_s * parameters.integral_gain_nm_per_rad;
            if !gain.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "sampled control tangent",
                });
            }
            return Ok([gain, 1.0, -gain, gain]);
        };
        // A power-limited endpoint is +/- P/|omega|. Its derivative is
        // -torque/omega in either rotation direction. A torque cap is constant.
        let speed = demand.measured_relative_speed_rad_s;
        let derivative = if speed != 0.0 && bound.abs() < cap {
            -bound / speed
        } else {
            0.0
        };
        if !derivative.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "power-limit control tangent",
            });
        }
        Ok([0.0, 0.0, derivative, -derivative])
    }
}

impl Component for SampledSpeedController {
    type State = SampledSpeedState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::component::SampledSpeedController",
        state_family: "sampled-speed-control",
        schema_grammar: "integral torque Nm; held torque Nm; normalized double-double phase seconds in [0,Ts); accepted sample count u64",
        codec_grammar: "five u64 words: integral bits, held bits, phase hi bits, phase lo bits, sample count",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &SampledSpeedState) -> Result<f64, ControlError> {
        self.validate_state(state)?;
        Ok(0.0)
    }

    fn limit_dt_s(&self, state: &SampledSpeedState, proposed_s: f64) -> Result<f64, ControlError> {
        self.validate_state(state)?;
        if !(proposed_s.is_finite() && proposed_s > 0.0) {
            return Err(invalid(
                "positive finite proposed control interval required",
            ));
        }
        Ok(self.interval(state, proposed_s))
    }

    fn next_event_s(&self, state: &SampledSpeedState) -> Option<f64> {
        Some(self.remaining(state))
    }

    fn propose(
        &self,
        old: &SampledSpeedState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SampledSpeedState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        poll(cx)?;
        self.validate(old, dt_s, inputs)?;
        if outputs.len() != 1 {
            return Err(invalid("one torque output required"));
        }
        let interval = self.interval(old, dt_s);
        if dt_s > interval {
            return Ok(Proposal::Shorten { dt_s: interval });
        }
        let mut next = *old;
        if old.phase_s == Dd::ZERO {
            let demand = self.demand(old, inputs, cx)?;
            let proposal = demand
                .finish_controlled(demand.requested_torque_nm, || cx.is_cancel_requested())?;
            next.pi = proposal.next_state;
            next.held_torque_nm = proposal.achievable_torque_nm;
            next.samples = old
                .samples
                .checked_add(1)
                .ok_or(ControlError::NumericalRange {
                    what: "accepted control sample count",
                })?;
        }
        let period_s = self.controller.parameters().sample_period_s;
        next.phase_s = phase_after(old.phase_s, period_s, dt_s);
        self.validate_state(&next)?;
        poll(cx)?;
        outputs[0] = next.held_torque_nm;
        *new = next;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }

    fn encode_state(&self, state: &SampledSpeedState, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        words.extend([
            state.pi.integral_torque_nm.to_bits(),
            state.held_torque_nm.to_bits(),
            state.phase_s.hi.to_bits(),
            state.phase_s.lo.to_bits(),
            state.samples,
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<SampledSpeedState> {
        let &[integral, held, hi, lo, samples] = words else {
            return None;
        };
        let state = SampledSpeedState {
            pi: SpeedControllerState {
                integral_torque_nm: f64::from_bits(integral),
            },
            held_torque_nm: f64::from_bits(held),
            phase_s: Dd {
                hi: f64::from_bits(hi),
                lo: f64::from_bits(lo),
            },
            samples,
        };
        self.validate_state(&state).ok().map(|()| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let p = self.controller.parameters();
        words.extend(
            [
                p.sample_period_s,
                p.proportional_gain_nm_s_per_rad,
                p.integral_gain_nm_per_rad,
                p.anti_windup_time_s,
                self.limits.positive_torque_limit_nm,
                self.limits.negative_torque_limit_nm,
                self.limits.motoring_power_w,
                self.limits.regeneration_power_w,
            ]
            .map(f64::to_bits),
        );
    }
}

impl PortTangent for SampledSpeedController {
    fn jvp(
        &self,
        old: &SampledSpeedState,
        dt_s: f64,
        inputs: &[f64],
        direction: &[f64],
        output: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        if direction.len() != 4 || output.len() != 1 || direction.iter().any(|x| !x.is_finite()) {
            return Err(invalid(
                "four finite control directions and one output required",
            ));
        }
        let gradient = self.gradient(old, dt_s, inputs, cx)?;
        let value = gradient
            .iter()
            .zip(direction)
            .fold(0.0, |sum, (g, d)| sum + g * d);
        if !value.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "sampled control JVP",
            });
        }
        poll(cx)?;
        output[0] = value;
        Ok(())
    }

    fn vjp(
        &self,
        old: &SampledSpeedState,
        dt_s: f64,
        inputs: &[f64],
        output: &[f64],
        inputs_bar: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        if output.len() != 1 || inputs_bar.len() != 4 || !output[0].is_finite() {
            return Err(invalid(
                "one finite control cotangent and four inputs required",
            ));
        }
        let values = self.gradient(old, dt_s, inputs, cx)?.map(|g| g * output[0]);
        if values.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "sampled control VJP",
            });
        }
        poll(cx)?;
        inputs_bar.copy_from_slice(&values);
        Ok(())
    }
}

/// Accepted state of a [`DelayedSignalComponent`]: its compensated clock and
/// the channel's retained samples and sampling phase.
///
/// Every field is in the Component codec, so in-flight delayed commands and
/// readings survive a durable snapshot and roll back with the plant.
#[derive(Debug, PartialEq)]
pub struct DelayedSignalState {
    clock_s: Dd,
    history: HistoryBuffer,
}

impl Clone for DelayedSignalState {
    fn clone(&self) -> Self {
        Self {
            clock_s: self.clock_s,
            history: self.history.clone(),
        }
    }

    /// Reuses the history storage: a warm candidate slot allocates nothing.
    fn clone_from(&mut self, source: &Self) {
        self.clock_s = source.clock_s;
        self.history.clone_from(&source.history);
    }
}

impl DelayedSignalState {
    /// Accepted time at the start of the next step [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.clock_s.to_f64()
    }

    /// The channel's retained samples and sampling phase.
    #[must_use]
    pub fn history(&self) -> &HistoryBuffer {
        &self.history
    }
}

/// One history channel as a pure signal Component: a transport delay, a
/// multi-rate sample-and-hold, or both.
///
/// Ports: signal input `input` and signal output `output`, each `dim` wide.
/// The input is taken as its value at the start of each accepted step, such
/// as a publishing `Mass` velocity. When a sampling tick has elapsed at that
/// start time ([`HistoryBuffer::is_due`]), the phase advances by whole
/// intervals and the input is inserted with that time stamp. The output, held
/// across the step, is the history read at `start - delay_s` in the channel's
/// mode. With zero delay and zero interval it is the input itself.
///
/// Steps are not shortened to land on ticks: as in MuJoCo, a tick is taken at
/// the first step that starts at or after it, and the continuous phase keeps
/// later ticks on their grid. A delayed read older than a full history's
/// oldest sample is refused instead of clamped; retain at least
/// `delay_s / h + 2` samples for steps of `h` seconds. The authored pre-history
/// in [`Self::initial_state`] answers reads before the first input.
///
/// At a fixed old state and step the output is affine in the input, with
/// slopes that move with the retained sample times: [`Class::Smooth`]. The
/// tangent is exact: the readout weight of the sample this step inserts, the
/// same for every coordinate. No power flows and no energy is stored.
#[derive(Debug, Clone)]
pub struct DelayedSignalComponent {
    spec: HistoryChannelSpec,
    ports: [PortSpec; 2],
}

impl DelayedSignalComponent {
    /// Place the authored channel on the kernel.
    pub fn new(spec: HistoryChannelSpec) -> Result<Self, ControlError> {
        let width = NonZeroUsize::new(spec.dim()).ok_or(ControlError::InvalidParameter {
            what: "history dimension must be at least 1",
        })?;
        Ok(Self {
            spec,
            ports: [
                PortSpec::signal_in(StableId::new("input").expect("static history port"), width),
                PortSpec::signal_out(StableId::new("output").expect("static history port"), width),
            ],
        })
    }

    /// The channel this component serves.
    #[must_use]
    pub const fn spec(&self) -> &HistoryChannelSpec {
        &self.spec
    }

    /// Start at `start_s` with an authored pre-history of the input.
    ///
    /// The samples in `history` answer reads before the first step's input.
    /// To hold `u0` before the start, as MuJoCo's reset does, author one sample
    /// a plant step `h` earlier: `HistoryBuffer::new(spec, start_s - h, &u0)`.
    /// A sample at `start_s` itself is overwritten by the first input.
    pub fn initial_state(
        &self,
        start_s: f64,
        history: HistoryBuffer,
    ) -> Result<DelayedSignalState, ControlError> {
        let state = DelayedSignalState {
            clock_s: Dd::from_f64(start_s),
            history,
        };
        self.validate_state(&state)?;
        Ok(state)
    }

    fn validate_state(&self, state: &DelayedSignalState) -> Result<(), ControlError> {
        let clock = state.clock_s;
        let newest = state.history.newest_time_s();
        if *state.history.spec() != self.spec
            || !clock.hi.is_finite()
            || !clock.lo.is_finite()
            || Dd::from_pair(clock.hi, clock.lo) != clock
            || !(newest <= clock.hi || same_instant(newest, clock.hi))
        {
            return Err(invalid(
                "delayed-signal state needs this channel and no sample after its clock",
            ));
        }
        Ok(())
    }

    fn validate(
        &self,
        state: &DelayedSignalState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(), ControlError> {
        self.validate_state(state)?;
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != self.spec.dim()
            || inputs.iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "positive finite step and dim finite signal values required",
            ));
        }
        Ok(())
    }

    /// Weight of this step's input in this step's output.
    fn feedthrough(&self, old: &DelayedSignalState) -> Result<f64, ControlError> {
        let now = old.clock_s.to_f64();
        if !old.history.is_due(now) {
            return Ok(0.0);
        }
        let query = old.history.delayed_time(now)?;
        old.history.appended_weight(now, query, self.spec.interp())
    }
}

impl Component for DelayedSignalComponent {
    type State = DelayedSignalState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::component::DelayedSignalComponent",
        state_family: "delayed-signal-history",
        schema_grammar: "normalized double-double clock seconds; history: normalized double-double latest sampling tick seconds, newest physical slot, retained count in 1..=capacity, capacity sample times seconds, capacity*dim signal values; unused slots zero",
        codec_grammar: "u64 words: clock hi bits, clock lo bits, tick hi bits, tick lo bits, cursor, retained, capacity time bits, capacity*dim value bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &DelayedSignalState) -> Result<f64, ControlError> {
        self.validate_state(state)?;
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &DelayedSignalState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut DelayedSignalState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        poll(cx)?;
        self.validate(old, dt_s, inputs)?;
        if outputs.len() != self.spec.dim() {
            return Err(invalid("dim signal outputs required"));
        }
        let clock = old.clock_s + Dd::from_f64(dt_s);
        if !(clock.hi.is_finite() && clock.lo.is_finite() && old.clock_s.lt(clock)) {
            return Err(ControlError::NumericalRange {
                what: "delayed-signal clock",
            });
        }
        let now = old.clock_s.to_f64();
        new.clone_from(old);
        if new.history.is_due(now) {
            new.history.advance_tick(now)?;
            new.history.insert(now, inputs)?;
        }
        let query = new.history.delayed_time(now)?;
        if new.history.is_full() && new.history.position_of(query)? == HistoryPosition::BeforeOldest
        {
            return Err(invalid(
                "delay reaches past the retained history; raise the capacity",
            ));
        }
        new.clock_s = clock;
        poll(cx)?;
        new.history.read_at(query, outputs)?;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }

    fn encode_state(&self, state: &DelayedSignalState, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        words.extend([state.clock_s.hi.to_bits(), state.clock_s.lo.to_bits()]);
        state.history.encode_words(words);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<DelayedSignalState> {
        let [hi, lo, rest @ ..] = words else {
            return None;
        };
        let state = DelayedSignalState {
            clock_s: Dd {
                hi: f64::from_bits(*hi),
                lo: f64::from_bits(*lo),
            },
            history: HistoryBuffer::decode_words(self.spec, rest).ok()?,
        };
        self.validate_state(&state).ok().map(|()| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.spec.identity_words(words);
    }
}

impl PortTangent for DelayedSignalComponent {
    fn jvp(
        &self,
        old: &DelayedSignalState,
        dt_s: f64,
        inputs: &[f64],
        direction: &[f64],
        output: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        self.validate(old, dt_s, inputs)?;
        let dim = self.spec.dim();
        if direction.len() != dim || output.len() != dim || direction.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("dim finite directions and dim outputs required"));
        }
        let weight = self.feedthrough(old)?;
        poll(cx)?;
        for (o, d) in output.iter_mut().zip(direction) {
            *o = weight * d;
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &DelayedSignalState,
        dt_s: f64,
        inputs: &[f64],
        output: &[f64],
        inputs_bar: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        self.validate(old, dt_s, inputs)?;
        let dim = self.spec.dim();
        if output.len() != dim || inputs_bar.len() != dim || output.iter().any(|x| !x.is_finite()) {
            return Err(invalid("dim finite cotangents and dim inputs required"));
        }
        let weight = self.feedthrough(old)?;
        poll(cx)?;
        for (bar, o) in inputs_bar.iter_mut().zip(output) {
            *bar = weight * o;
        }
        Ok(())
    }
}

/// Accepted digital state of a [`SampledMpcController`].
///
/// Holds the receding-horizon command between samples, the compensated
/// double-double sampling phase, and cumulative QP/constraint diagnostics.
/// None of these fields represent physical stored energy.
#[derive(Debug, PartialEq)]
pub struct SampledMpcState {
    held_control: Vec<f64>,
    phase_s: Dd,
    samples: u64,
    last_qp_iterations: u64,
    max_qp_iterations: u64,
    active_constraint_samples: u64,
    infeasible_samples: u64,
    last_primal_violation: f64,
    max_primal_violation: f64,
    last_optimizer_error_bound: f64,
    max_optimizer_error_bound: f64,
}

impl Clone for SampledMpcState {
    fn clone(&self) -> Self {
        Self {
            held_control: self.held_control.clone(),
            phase_s: self.phase_s,
            samples: self.samples,
            last_qp_iterations: self.last_qp_iterations,
            max_qp_iterations: self.max_qp_iterations,
            active_constraint_samples: self.active_constraint_samples,
            infeasible_samples: self.infeasible_samples,
            last_primal_violation: self.last_primal_violation,
            max_primal_violation: self.max_primal_violation,
            last_optimizer_error_bound: self.last_optimizer_error_bound,
            max_optimizer_error_bound: self.max_optimizer_error_bound,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.held_control.clone_from(&source.held_control);
        self.phase_s = source.phase_s;
        self.samples = source.samples;
        self.last_qp_iterations = source.last_qp_iterations;
        self.max_qp_iterations = source.max_qp_iterations;
        self.active_constraint_samples = source.active_constraint_samples;
        self.infeasible_samples = source.infeasible_samples;
        self.last_primal_violation = source.last_primal_violation;
        self.max_primal_violation = source.max_primal_violation;
        self.last_optimizer_error_bound = source.last_optimizer_error_bound;
        self.max_optimizer_error_bound = source.max_optimizer_error_bound;
    }
}

impl SampledMpcState {
    /// Held control move from the most recent accepted sample.
    #[must_use]
    pub fn held_control(&self) -> &[f64] {
        &self.held_control
    }

    /// Time elapsed since the last sample boundary \[s\].
    #[must_use]
    pub fn phase_s(&self) -> f64 {
        self.phase_s.to_f64()
    }

    /// Number of accepted MPC samples.
    #[must_use]
    pub const fn samples(&self) -> u64 {
        self.samples
    }

    /// QP iterations consumed by the most recent sample.
    #[must_use]
    pub const fn last_qp_iterations(&self) -> u64 {
        self.last_qp_iterations
    }

    /// Worst-case QP iterations consumed across all accepted samples.
    #[must_use]
    pub const fn max_qp_iterations(&self) -> u64 {
        self.max_qp_iterations
    }

    /// Accepted samples where at least one inequality constraint was active.
    #[must_use]
    pub const fn active_constraint_samples(&self) -> u64 {
        self.active_constraint_samples
    }

    /// Accepted samples where constraints were reported infeasible.
    #[must_use]
    pub const fn infeasible_samples(&self) -> u64 {
        self.infeasible_samples
    }

    /// Primal constraint violation at the most recent sample.
    #[must_use]
    pub const fn last_primal_violation(&self) -> f64 {
        self.last_primal_violation
    }

    /// Worst-case primal constraint violation across all accepted samples.
    #[must_use]
    pub const fn max_primal_violation(&self) -> f64 {
        self.max_primal_violation
    }

    /// Certified upper bound on `||U - U*||_2` at the most recent sample.
    #[must_use]
    pub const fn last_optimizer_error_bound(&self) -> f64 {
        self.last_optimizer_error_bound
    }

    /// Worst-case certified optimizer error bound across all accepted samples.
    #[must_use]
    pub const fn max_optimizer_error_bound(&self) -> f64 {
        self.max_optimizer_error_bound
    }
}

/// Constrained receding-horizon MPC as a pure signal [`Component`].
///
/// Signal inputs in order: `state` (width `n`), `state_ref` (width `n`),
/// `input_ref` (width `m`). Signal output: `control` (width `m`).
///
/// At each sample boundary (`phase_s == 0`) the wrapped [`MpcController`] solves
/// its condensed strictly convex QP within the declared fixed iteration budget,
/// holds `u_0` across plant substeps, and retains the exact QP diagnostics in
/// Component state so checkpoints, rollbacks, and cancellations stay pure.
/// By default an infeasible QP is recorded explicitly in
/// [`SampledMpcState::infeasible_samples`] and [`SampledMpcState::max_primal_violation`]
/// rather than silently ignored; call [`Self::with_refuse_infeasible`] to refuse
/// infeasible samples as a hard [`ControlError::InvalidSample`].
#[derive(Debug, Clone)]
pub struct SampledMpcController {
    mpc: MpcController,
    sample_period_s: f64,
    refuse_infeasible: bool,
    ports: [PortSpec; 4],
}

impl SampledMpcController {
    /// Wrap a pre-factored discrete-time [`MpcController`] as a [`Component`].
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if the discrete model lacks a positive
    /// finite sample period or positive state/input dimensions.
    pub fn new(mpc: MpcController) -> Result<Self, ControlError> {
        let Some(sample_period_s) = mpc.model().dt_s else {
            return Err(ControlError::InvalidParameter {
                what: "SampledMpcController requires a discrete-time MpcController",
            });
        };
        if !(sample_period_s.is_finite() && sample_period_s > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "MPC sample period must be positive and finite",
            });
        }
        let n = NonZeroUsize::new(mpc.model().state_dim()).ok_or(
            ControlError::InvalidParameter {
                what: "MPC state dimension must be at least 1",
            },
        )?;
        let m = NonZeroUsize::new(mpc.model().input_dim()).ok_or(
            ControlError::InvalidParameter {
                what: "MPC input dimension must be at least 1",
            },
        )?;
        Ok(Self {
            mpc,
            sample_period_s,
            refuse_infeasible: false,
            ports: [
                PortSpec::signal_in(StableId::new("state").expect("static mpc port"), n),
                PortSpec::signal_in(StableId::new("state_ref").expect("static mpc port"), n),
                PortSpec::signal_in(StableId::new("input_ref").expect("static mpc port"), m),
                PortSpec::signal_out(StableId::new("control").expect("static mpc port"), m),
            ],
        })
    }

    /// Configure whether an infeasible QP refuses the step instead of recording
    /// the violation in [`SampledMpcState`].
    #[must_use]
    pub const fn with_refuse_infeasible(mut self, refuse: bool) -> Self {
        self.refuse_infeasible = refuse;
        self
    }

    /// Underlying constrained MPC solver.
    #[must_use]
    pub const fn mpc(&self) -> &MpcController {
        &self.mpc
    }

    /// Fixed sample period \[s\].
    #[must_use]
    pub const fn sample_period_s(&self) -> f64 {
        self.sample_period_s
    }

    /// Initial state at a sample boundary holding the model's equilibrium input.
    #[must_use]
    pub fn initial_state(&self) -> SampledMpcState {
        SampledMpcState {
            held_control: self.mpc.model().u_eq.clone(),
            phase_s: Dd::ZERO,
            samples: 0,
            last_qp_iterations: 0,
            max_qp_iterations: 0,
            active_constraint_samples: 0,
            infeasible_samples: 0,
            last_primal_violation: 0.0,
            max_primal_violation: 0.0,
            last_optimizer_error_bound: 0.0,
            max_optimizer_error_bound: 0.0,
        }
    }

    fn validate_state(&self, state: &SampledMpcState) -> Result<(), ControlError> {
        let m = self.mpc.model().input_dim();
        let valid_counts = state.last_qp_iterations <= state.max_qp_iterations
            && state.active_constraint_samples <= state.samples
            && state.infeasible_samples <= state.samples;
        let valid_violations = state.last_primal_violation.is_finite()
            && state.max_primal_violation.is_finite()
            && state.last_primal_violation >= 0.0
            && state.max_primal_violation >= state.last_primal_violation;
        let valid_bounds = !state.last_optimizer_error_bound.is_nan()
            && !state.max_optimizer_error_bound.is_nan()
            && state.last_optimizer_error_bound >= 0.0
            && state.max_optimizer_error_bound >= state.last_optimizer_error_bound;
        let at_start = state.phase_s == Dd::ZERO
            && state.last_qp_iterations == 0
            && state.max_qp_iterations == 0
            && state.active_constraint_samples == 0
            && state.infeasible_samples == 0
            && state.last_primal_violation == 0.0
            && state.max_primal_violation == 0.0
            && state.last_optimizer_error_bound == 0.0
            && state.max_optimizer_error_bound == 0.0;
        if state.held_control.len() != m
            || !state.held_control.iter().all(|v| v.is_finite())
            || !is_sample_phase(state.phase_s, self.sample_period_s)
            || !valid_counts
            || !valid_violations
            || !valid_bounds
            || (state.samples == 0 && !at_start)
        {
            return Err(invalid("invalid sampled MPC state or phase"));
        }
        Ok(())
    }
}

impl Component for SampledMpcController {
    type State = SampledMpcState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::component::SampledMpcController",
        state_family: "sampled-mpc-control",
        schema_grammar: "held_control[m] f64; normalized double-double phase seconds in [0,Ts); samples, last/max qp iterations, active/infeasible sample counts u64; last/max primal violation and last/max optimizer error bound f64",
        codec_grammar: "m + 11 u64 words: held_control bits, phase hi/lo bits, five u64 counts, four f64 diagnostic bit patterns",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &SampledMpcState) -> Result<f64, ControlError> {
        self.validate_state(state)?;
        Ok(0.0)
    }

    fn limit_dt_s(&self, state: &SampledMpcState, proposed_s: f64) -> Result<f64, ControlError> {
        self.validate_state(state)?;
        if !(proposed_s.is_finite() && proposed_s > 0.0) {
            return Err(invalid("positive finite proposed MPC interval required"));
        }
        Ok(step_within_sample(
            state.phase_s,
            self.sample_period_s,
            proposed_s,
        ))
    }

    fn next_event_s(&self, state: &SampledMpcState) -> Option<f64> {
        Some(until_sample(state.phase_s, self.sample_period_s))
    }

    fn propose(
        &self,
        old: &SampledMpcState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SampledMpcState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        poll(cx)?;
        self.validate_state(old)?;
        let n = self.mpc.model().state_dim();
        let m = self.mpc.model().input_dim();
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 2 * n + m
            || outputs.len() != m
            || inputs.iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "positive finite step and finite MPC state/reference signals required",
            ));
        }
        let allowed = step_within_sample(old.phase_s, self.sample_period_s, dt_s);
        if dt_s > allowed {
            return Ok(Proposal::Shorten { dt_s: allowed });
        }
        let mut next = old.clone();
        if old.phase_s == Dd::ZERO {
            let x = &inputs[..n];
            let x_ref = &inputs[n..2 * n];
            let u_ref = &inputs[2 * n..2 * n + m];
            let report = self.mpc.compute(x, x_ref, u_ref)?;
            if report.infeasible && self.refuse_infeasible {
                return Err(invalid("MPC QP constraints are infeasible at this state"));
            }
            let qp_iters = report.qp_iterations as u64;
            next.held_control.clone_from(&report.control);
            next.samples = old
                .samples
                .checked_add(1)
                .ok_or(ControlError::NumericalRange {
                    what: "accepted MPC sample count",
                })?;
            next.last_qp_iterations = qp_iters;
            next.max_qp_iterations = old.max_qp_iterations.max(qp_iters);
            if report.active_constraints > 0 {
                next.active_constraint_samples += 1;
            }
            if report.infeasible {
                next.infeasible_samples += 1;
            }
            next.last_primal_violation = report.primal_violation;
            next.max_primal_violation = old.max_primal_violation.max(report.primal_violation);
            next.last_optimizer_error_bound = report.optimizer_error_bound;
            next.max_optimizer_error_bound =
                old.max_optimizer_error_bound.max(report.optimizer_error_bound);
        }
        next.phase_s = phase_after(old.phase_s, self.sample_period_s, dt_s);
        self.validate_state(&next)?;
        poll(cx)?;
        outputs.copy_from_slice(&next.held_control);
        new.clone_from(&next);
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }

    fn encode_state(&self, state: &SampledMpcState, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        words.extend(state.held_control.iter().map(|v| v.to_bits()));
        words.extend([
            state.phase_s.hi.to_bits(),
            state.phase_s.lo.to_bits(),
            state.samples,
            state.last_qp_iterations,
            state.max_qp_iterations,
            state.active_constraint_samples,
            state.infeasible_samples,
            state.last_primal_violation.to_bits(),
            state.max_primal_violation.to_bits(),
            state.last_optimizer_error_bound.to_bits(),
            state.max_optimizer_error_bound.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<SampledMpcState> {
        let m = self.mpc.model().input_dim();
        if words.len() != m + 11 {
            return None;
        }
        let held_control: Vec<f64> = words[..m].iter().map(|&w| f64::from_bits(w)).collect();
        let tail = &words[m..];
        let state = SampledMpcState {
            held_control,
            phase_s: Dd {
                hi: f64::from_bits(tail[0]),
                lo: f64::from_bits(tail[1]),
            },
            samples: tail[2],
            last_qp_iterations: tail[3],
            max_qp_iterations: tail[4],
            active_constraint_samples: tail[5],
            infeasible_samples: tail[6],
            last_primal_violation: f64::from_bits(tail[7]),
            max_primal_violation: f64::from_bits(tail[8]),
            last_optimizer_error_bound: f64::from_bits(tail[9]),
            max_optimizer_error_bound: f64::from_bits(tail[10]),
        };
        self.validate_state(&state).ok().map(|()| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let model = self.mpc.model();
        words.extend([
            self.sample_period_s.to_bits(),
            model.state_dim() as u64,
            model.input_dim() as u64,
            self.mpc.horizon() as u64,
            self.mpc.max_qp_iterations() as u64,
            self.mpc.qp_tolerance().to_bits(),
            u64::from(self.refuse_infeasible),
        ]);
        words.extend(model.a.as_slice().iter().map(|v| v.to_bits()));
        words.extend(model.b.as_slice().iter().map(|v| v.to_bits()));
        words.extend(model.x_eq.iter().map(|v| v.to_bits()));
        words.extend(model.u_eq.iter().map(|v| v.to_bits()));
        words.push(self.mpc.input_bounds_delta().len() as u64);
        for &(lo, hi) in self.mpc.input_bounds_delta() {
            words.extend([lo.to_bits(), hi.to_bits()]);
        }
        words.push(self.mpc.state_constraints().len() as u64);
        for sc in self.mpc.state_constraints() {
            words.extend(sc.weights.iter().map(|v| v.to_bits()));
            words.extend([sc.lower.to_bits(), sc.upper.to_bits()]);
        }
    }
}

impl PortTangent for SampledMpcController {
    fn jvp(
        &self,
        old: &SampledMpcState,
        dt_s: f64,
        inputs: &[f64],
        direction: &[f64],
        output: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        self.validate_state(old)?;
        let n = self.mpc.model().state_dim();
        let m = self.mpc.model().input_dim();
        let n_in = 2 * n + m;
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != n_in
            || direction.len() != n_in
            || output.len() != m
            || inputs.iter().chain(direction).any(|x| !x.is_finite())
        {
            return Err(invalid(
                "positive finite step and finite MPC JVP vectors required",
            ));
        }
        if dt_s > step_within_sample(old.phase_s, self.sample_period_s, dt_s) {
            return Err(invalid("a tangent cannot cross a controller sample"));
        }
        if old.phase_s != Dd::ZERO {
            output.fill(0.0);
            poll(cx)?;
            return Ok(());
        }
        let jac = self
            .mpc
            .jacobian_u0(&inputs[..n], &inputs[n..2 * n], &inputs[2 * n..n_in])?;
        let vals = jac.mul_vec(direction)?;
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "sampled MPC JVP",
            });
        }
        poll(cx)?;
        output.copy_from_slice(&vals);
        Ok(())
    }

    fn vjp(
        &self,
        old: &SampledMpcState,
        dt_s: f64,
        inputs: &[f64],
        output: &[f64],
        inputs_bar: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        self.validate_state(old)?;
        let n = self.mpc.model().state_dim();
        let m = self.mpc.model().input_dim();
        let n_in = 2 * n + m;
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != n_in
            || output.len() != m
            || inputs_bar.len() != n_in
            || inputs.iter().chain(output).any(|x| !x.is_finite())
        {
            return Err(invalid(
                "positive finite step and finite MPC VJP vectors required",
            ));
        }
        if dt_s > step_within_sample(old.phase_s, self.sample_period_s, dt_s) {
            return Err(invalid("a tangent cannot cross a controller sample"));
        }
        if old.phase_s != Dd::ZERO {
            inputs_bar.fill(0.0);
            poll(cx)?;
            return Ok(());
        }
        let jac = self
            .mpc
            .jacobian_u0(&inputs[..n], &inputs[n..2 * n], &inputs[2 * n..n_in])?;
        let vals = jac.transpose().mul_vec(output)?;
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "sampled MPC VJP",
            });
        }
        poll(cx)?;
        inputs_bar.copy_from_slice(&vals);
        Ok(())
    }
}

/// Robustness certificate retained alongside a [`SampledHinfController`].
#[derive(Debug, Clone, PartialEq)]
pub struct SampledHinfCertificate {
    /// Certified $H_\infty$ upper bound `gamma` (`||T_zw||_inf < gamma`).
    pub gamma_bound: f64,
    /// Independently evaluated peak closed-loop singular value `||T_zw||_inf`.
    pub achieved_hinf_norm: f64,
    /// Frequency \[rad/s\] where the peak singular value occurred.
    pub peak_frequency_rad_s: f64,
    /// Small-Gain unstructured model-error bound `1 / gamma`.
    pub guaranteed_model_error_bound: f64,
    /// Plain-language translation of the Small-Gain model-error margin.
    pub model_error_summary: String,
    /// Classical SISO open-loop gain and phase margins, when computed.
    pub margins: Option<LoopMargins>,
}

/// Accepted digital state of a [`SampledHinfController`].
///
/// Carries the discrete dynamic compensator state `x_k`, held output command,
/// double-double sample phase, and sample/saturation counts inside the
/// Component state codec so checkpoints and rollbacks replay identically.
#[derive(Debug, PartialEq)]
pub struct SampledHinfState {
    controller_state: Vec<f64>,
    held_control: Vec<f64>,
    phase_s: Dd,
    samples: u64,
    saturated_samples: u64,
}

impl Clone for SampledHinfState {
    fn clone(&self) -> Self {
        Self {
            controller_state: self.controller_state.clone(),
            held_control: self.held_control.clone(),
            phase_s: self.phase_s,
            samples: self.samples,
            saturated_samples: self.saturated_samples,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.controller_state.clone_from(&source.controller_state);
        self.held_control.clone_from(&source.held_control);
        self.phase_s = source.phase_s;
        self.samples = source.samples;
        self.saturated_samples = source.saturated_samples;
    }
}

impl SampledHinfState {
    /// Internal discrete compensator state `x_k`.
    #[must_use]
    pub fn controller_state(&self) -> &[f64] {
        &self.controller_state
    }

    /// Control output held since the most recent sample.
    #[must_use]
    pub fn held_control(&self) -> &[f64] {
        &self.held_control
    }

    /// Time elapsed since the last sample boundary \[s\].
    #[must_use]
    pub fn phase_s(&self) -> f64 {
        self.phase_s.to_f64()
    }

    /// Accepted sample count.
    #[must_use]
    pub const fn samples(&self) -> u64 {
        self.samples
    }

    /// Accepted samples where at least one output channel hit its clamp.
    #[must_use]
    pub const fn saturated_samples(&self) -> u64 {
        self.saturated_samples
    }
}

/// Sampled-data robust $H_\infty$ linear dynamic compensator as a pure signal
/// [`Component`] with exact [`PortTangent`].
///
/// Signal inputs in order: `reference` (width `p`), `measurement` (width `p`),
/// `feedforward` (width `m`). Signal output: `control` (width `m`).
///
/// At each sample boundary (`phase_s == 0`) with error `e_k = reference - measurement`:
/// `u_k = clamp(C x_k + D e_k + feedforward, output_bounds)` and
/// `x_{k+1} = A x_k + B e_k`. The output `u_k` is held across plant substeps,
/// and no step crosses a sample boundary.
#[derive(Debug, Clone)]
pub struct SampledHinfController {
    a: DenseMat,
    b: DenseMat,
    c: DenseMat,
    d: DenseMat,
    sample_period_s: f64,
    output_bounds: Vec<(f64, f64)>,
    certificate: Option<SampledHinfCertificate>,
    ports: [PortSpec; 4],
}

impl SampledHinfController {
    /// Build a [`Component`] from a discretized [`DiscreteController`] and
    /// per-channel output bounds `(lo, hi)` (use `(f64::NEG_INFINITY, f64::INFINITY)`
    /// for unbounded channels).
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if dimensions, sample period, or bounds are invalid.
    pub fn from_discrete(
        controller: &DiscreteController,
        output_bounds: Vec<(f64, f64)>,
    ) -> Result<Self, ControlError> {
        let nk = controller.a.rows();
        let p = controller.b.cols();
        let m = controller.c.rows();
        if controller.a.cols() != nk
            || controller.b.rows() != nk
            || controller.c.cols() != nk
            || controller.d.rows() != m
            || controller.d.cols() != p
            || !(controller.dt_s.is_finite() && controller.dt_s > 0.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "invalid DiscreteController dimensions or sample period",
            });
        }
        let p_nz = NonZeroUsize::new(p).ok_or(ControlError::InvalidParameter {
            what: "H-infinity measurement dimension must be at least 1",
        })?;
        let m_nz = NonZeroUsize::new(m).ok_or(ControlError::InvalidParameter {
            what: "H-infinity control dimension must be at least 1",
        })?;
        if output_bounds.len() != m
            || output_bounds
                .iter()
                .any(|&(lo, hi)| lo.is_nan() || hi.is_nan() || lo > hi)
        {
            return Err(ControlError::InvalidParameter {
                what: "invalid H-infinity output bounds",
            });
        }
        Ok(Self {
            a: controller.a.clone(),
            b: controller.b.clone(),
            c: controller.c.clone(),
            d: controller.d.clone(),
            sample_period_s: controller.dt_s,
            output_bounds,
            certificate: None,
            ports: [
                PortSpec::signal_in(StableId::new("reference").expect("static hinf port"), p_nz),
                PortSpec::signal_in(
                    StableId::new("measurement").expect("static hinf port"),
                    p_nz,
                ),
                PortSpec::signal_in(
                    StableId::new("feedforward").expect("static hinf port"),
                    m_nz,
                ),
                PortSpec::signal_out(StableId::new("control").expect("static hinf port"), m_nz),
            ],
        })
    }

    /// Tustin-discretize a certified [`HinfSynthesisReport`] at `sample_period_s`
    /// and attach its $H_\infty$ robustness certificate and optional SISO loop margins.
    ///
    /// # Errors
    /// Propagates Tustin discretization and [`Self::from_discrete`] errors.
    pub fn from_synthesis(
        report: &HinfSynthesisReport,
        margins: Option<LoopMargins>,
        sample_period_s: f64,
        output_bounds: Vec<(f64, f64)>,
    ) -> Result<Self, ControlError> {
        let disc = report.controller.to_discrete_tustin(sample_period_s)?;
        let mut comp = Self::from_discrete(&disc, output_bounds)?;
        comp.certificate = Some(SampledHinfCertificate {
            gamma_bound: report.gamma_bound,
            achieved_hinf_norm: report.achieved_hinf_norm,
            peak_frequency_rad_s: report.peak_frequency_rad_s,
            guaranteed_model_error_bound: report.guaranteed_model_error_bound,
            model_error_summary: report.model_error_summary.clone(),
            margins,
        });
        Ok(comp)
    }

    /// Fixed sample period \[s\].
    #[must_use]
    pub const fn sample_period_s(&self) -> f64 {
        self.sample_period_s
    }

    /// Attached synthesis robustness certificate, if constructed via [`Self::from_synthesis`].
    #[must_use]
    pub const fn certificate(&self) -> Option<&SampledHinfCertificate> {
        self.certificate.as_ref()
    }

    /// Zero initial state at a sample boundary with held control clamped into bounds.
    #[must_use]
    pub fn initial_state(&self) -> SampledHinfState {
        let held_control = self
            .output_bounds
            .iter()
            .map(|&(lo, hi)| 0.0_f64.clamp(lo, hi))
            .collect();
        SampledHinfState {
            controller_state: vec![0.0; self.a.rows()],
            held_control,
            phase_s: Dd::ZERO,
            samples: 0,
            saturated_samples: 0,
        }
    }

    fn validate_state(&self, state: &SampledHinfState) -> Result<(), ControlError> {
        let nk = self.a.rows();
        let m = self.c.rows();
        if state.controller_state.len() != nk
            || state.held_control.len() != m
            || !state.controller_state.iter().all(|v| v.is_finite())
            || !state.held_control.iter().all(|v| v.is_finite())
            || state
                .held_control
                .iter()
                .zip(&self.output_bounds)
                .any(|(&v, &(lo, hi))| v < lo || v > hi)
            || !is_sample_phase(state.phase_s, self.sample_period_s)
            || state.saturated_samples > state.samples
            || (state.samples == 0 && (state.phase_s != Dd::ZERO || state.saturated_samples != 0))
        {
            return Err(invalid("invalid sampled H-infinity controller state or phase"));
        }
        Ok(())
    }

    fn eval_sample_raw(
        &self,
        old: &SampledHinfState,
        inputs: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), ControlError> {
        let p = self.b.cols();
        let m = self.c.rows();
        let reference = &inputs[..p];
        let measurement = &inputs[p..2 * p];
        let feedforward = &inputs[2 * p..2 * p + m];
        let err: Vec<f64> = reference
            .iter()
            .zip(measurement)
            .map(|(r, y)| r - y)
            .collect();
        let cx = self.c.mul_vec(&old.controller_state)?;
        let de = self.d.mul_vec(&err)?;
        let mut u_raw = Vec::with_capacity(m);
        for j in 0..m {
            let v = cx[j] + de[j] + feedforward[j];
            if !v.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "sampled H-infinity output",
                });
            }
            u_raw.push(v);
        }
        Ok((err, u_raw))
    }
}

impl Component for SampledHinfController {
    type State = SampledHinfState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::component::SampledHinfController",
        state_family: "sampled-hinf-control",
        schema_grammar: "controller_state[nk] f64; held_control[m] f64; normalized double-double phase seconds in [0,Ts); samples and saturated_samples u64",
        codec_grammar: "nk + m + 4 u64 words: controller_state bits, held_control bits, phase hi/lo bits, samples, saturated_samples",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        if self
            .output_bounds
            .iter()
            .all(|&(lo, hi)| lo.is_infinite() && hi.is_infinite())
        {
            Class::Smooth
        } else {
            Class::NonSmooth
        }
    }

    fn stored_energy_j(&self, state: &SampledHinfState) -> Result<f64, ControlError> {
        self.validate_state(state)?;
        Ok(0.0)
    }

    fn limit_dt_s(&self, state: &SampledHinfState, proposed_s: f64) -> Result<f64, ControlError> {
        self.validate_state(state)?;
        if !(proposed_s.is_finite() && proposed_s > 0.0) {
            return Err(invalid(
                "positive finite proposed H-infinity interval required",
            ));
        }
        Ok(step_within_sample(
            state.phase_s,
            self.sample_period_s,
            proposed_s,
        ))
    }

    fn next_event_s(&self, state: &SampledHinfState) -> Option<f64> {
        Some(until_sample(state.phase_s, self.sample_period_s))
    }

    fn propose(
        &self,
        old: &SampledHinfState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SampledHinfState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        poll(cx)?;
        self.validate_state(old)?;
        let p = self.b.cols();
        let m = self.c.rows();
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 2 * p + m
            || outputs.len() != m
            || inputs.iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "positive finite step and finite H-infinity signals required",
            ));
        }
        let allowed = step_within_sample(old.phase_s, self.sample_period_s, dt_s);
        if dt_s > allowed {
            return Ok(Proposal::Shorten { dt_s: allowed });
        }
        let mut next = old.clone();
        if old.phase_s == Dd::ZERO {
            let (err, u_raw) = self.eval_sample_raw(old, inputs)?;
            let mut saturated = false;
            for (j, (&raw, &(lo, hi))) in u_raw.iter().zip(&self.output_bounds).enumerate() {
                let clamped = raw.clamp(lo, hi);
                if clamped != raw {
                    saturated = true;
                }
                next.held_control[j] = clamped;
            }
            let ax = self.a.mul_vec(&old.controller_state)?;
            let be = self.b.mul_vec(&err)?;
            for (dst, (a_i, b_i)) in next.controller_state.iter_mut().zip(ax.iter().zip(&be)) {
                let v = a_i + b_i;
                if !v.is_finite() {
                    return Err(ControlError::NumericalRange {
                        what: "sampled H-infinity next state",
                    });
                }
                *dst = v;
            }
            next.samples = old
                .samples
                .checked_add(1)
                .ok_or(ControlError::NumericalRange {
                    what: "accepted H-infinity sample count",
                })?;
            if saturated {
                next.saturated_samples += 1;
            }
        }
        next.phase_s = phase_after(old.phase_s, self.sample_period_s, dt_s);
        self.validate_state(&next)?;
        poll(cx)?;
        outputs.copy_from_slice(&next.held_control);
        new.clone_from(&next);
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }

    fn encode_state(&self, state: &SampledHinfState, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        words.extend(state.controller_state.iter().map(|v| v.to_bits()));
        words.extend(state.held_control.iter().map(|v| v.to_bits()));
        words.extend([
            state.phase_s.hi.to_bits(),
            state.phase_s.lo.to_bits(),
            state.samples,
            state.saturated_samples,
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<SampledHinfState> {
        let nk = self.a.rows();
        let m = self.c.rows();
        if words.len() != nk + m + 4 {
            return None;
        }
        let controller_state: Vec<f64> = words[..nk].iter().map(|&w| f64::from_bits(w)).collect();
        let held_control: Vec<f64> = words[nk..nk + m]
            .iter()
            .map(|&w| f64::from_bits(w))
            .collect();
        let tail = &words[nk + m..];
        let state = SampledHinfState {
            controller_state,
            held_control,
            phase_s: Dd {
                hi: f64::from_bits(tail[0]),
                lo: f64::from_bits(tail[1]),
            },
            samples: tail[2],
            saturated_samples: tail[3],
        };
        self.validate_state(&state).ok().map(|()| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.sample_period_s.to_bits(),
            self.a.rows() as u64,
            self.b.cols() as u64,
            self.c.rows() as u64,
        ]);
        words.extend(self.a.as_slice().iter().map(|v| v.to_bits()));
        words.extend(self.b.as_slice().iter().map(|v| v.to_bits()));
        words.extend(self.c.as_slice().iter().map(|v| v.to_bits()));
        words.extend(self.d.as_slice().iter().map(|v| v.to_bits()));
        for &(lo, hi) in &self.output_bounds {
            words.extend([lo.to_bits(), hi.to_bits()]);
        }
    }
}

impl PortTangent for SampledHinfController {
    fn jvp(
        &self,
        old: &SampledHinfState,
        dt_s: f64,
        inputs: &[f64],
        direction: &[f64],
        output: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        self.validate_state(old)?;
        let p = self.b.cols();
        let m = self.c.rows();
        let n_in = 2 * p + m;
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != n_in
            || direction.len() != n_in
            || output.len() != m
            || inputs.iter().chain(direction).any(|x| !x.is_finite())
        {
            return Err(invalid(
                "positive finite step and finite H-infinity JVP vectors required",
            ));
        }
        if dt_s > step_within_sample(old.phase_s, self.sample_period_s, dt_s) {
            return Err(invalid("a tangent cannot cross a controller sample"));
        }
        if old.phase_s != Dd::ZERO {
            output.fill(0.0);
            poll(cx)?;
            return Ok(());
        }
        let (_, u_raw) = self.eval_sample_raw(old, inputs)?;
        let d_err: Vec<f64> = direction[..p]
            .iter()
            .zip(&direction[p..2 * p])
            .map(|(dr, dy)| dr - dy)
            .collect();
        let d_de = self.d.mul_vec(&d_err)?;
        let d_ff = &direction[2 * p..n_in];
        for j in 0..m {
            let (lo, hi) = self.output_bounds[j];
            let val = if u_raw[j] <= lo || u_raw[j] >= hi {
                0.0
            } else {
                d_de[j] + d_ff[j]
            };
            if !val.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "sampled H-infinity JVP",
                });
            }
            output[j] = val;
        }
        poll(cx)?;
        Ok(())
    }

    fn vjp(
        &self,
        old: &SampledHinfState,
        dt_s: f64,
        inputs: &[f64],
        output: &[f64],
        inputs_bar: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        self.validate_state(old)?;
        let p = self.b.cols();
        let m = self.c.rows();
        let n_in = 2 * p + m;
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != n_in
            || output.len() != m
            || inputs_bar.len() != n_in
            || inputs.iter().chain(output).any(|x| !x.is_finite())
        {
            return Err(invalid(
                "positive finite step and finite H-infinity VJP vectors required",
            ));
        }
        if dt_s > step_within_sample(old.phase_s, self.sample_period_s, dt_s) {
            return Err(invalid("a tangent cannot cross a controller sample"));
        }
        if old.phase_s != Dd::ZERO {
            inputs_bar.fill(0.0);
            poll(cx)?;
            return Ok(());
        }
        let (_, u_raw) = self.eval_sample_raw(old, inputs)?;
        let mut active_bar = vec![0.0; m];
        for j in 0..m {
            let (lo, hi) = self.output_bounds[j];
            active_bar[j] = if u_raw[j] <= lo || u_raw[j] >= hi {
                0.0
            } else {
                output[j]
            };
        }
        let ref_bar = self.d.transpose().mul_vec(&active_bar)?;
        for i in 0..p {
            let v = ref_bar[i];
            if !v.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "sampled H-infinity VJP",
                });
            }
            inputs_bar[i] = v;
            inputs_bar[p + i] = -v;
        }
        for j in 0..m {
            inputs_bar[2 * p + j] = active_bar[j];
        }
        poll(cx)?;
        Ok(())
    }
}
