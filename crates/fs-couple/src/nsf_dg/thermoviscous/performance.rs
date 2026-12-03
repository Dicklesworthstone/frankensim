//! Continuing observation of resolved flow, complete fields and finite ducts.
//!
//! Every source control belongs to the original physical interval. The shared
//! NSF observation clock projects actual interval means when the output clock
//! differs; the existing DG exterior and original resolved escape tile receivers
//! supply signed microphone pressure. No physical state is retimed or
//! reconstructed from audio samples.

use super::{NsfThermoviscousDg, NsfThermoviscousDgFrame};
use crate::acoustic_realize::AcousticRealizeError;
use crate::bernoulli_aperture::performance::ApertureObservation;
use crate::cavity_modal::interior::thermoviscous::dg::ThermoviscousDg;
use crate::nsf_dg::{NsfDgDrive, NsfDgError, same_clock};
use crate::nsf_dg::performance::{NsfDgColdObservers, ReservoirObservation, clock::IntervalClock, source_intervals_for};
use crate::nsf_dg::performance::reservoir::{self, ReservoirPressure};
use crate::nsf_dg::performance::bandlimited::BandlimitedObservation;
use crate::pcm_wav::baffled::BaffledPressure;
use crate::pcm_wav::baffled::gas::{GasPropagation, GasPropagationReport};
use crate::pcm_wav::baffled::tiles::BaffledTilePressure;
use crate::pcm_wav::observation::PressureRenderer;
use crate::pcm_wav::observation::resample::{BandlimitedObservationPolicy, BandlimitedResampler};
use crate::render::RenderError;
use fs_exec::CancelGate;
use fs_lbm::lattice3::Lattice3;
use std::sync::Arc;

/// Native composition of a cold resolved source with a complete 3-D acoustic field.
pub mod file;

fn sizing(what: &'static str) -> RenderError { RenderError::Sizing { what } }
fn physical(error: NsfDgError) -> RenderError {
    RenderError::Voice(match error {
        NsfDgError::Cancelled => AcousticRealizeError::Cancelled,
        other => AcousticRealizeError::Nonlinear(other.to_string()),
    })
}

/// One original FE-to-duct connection inside an explicitly selected acoustic
/// assembly. The port is its FE identity, not an attachment-list position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsfThermoviscousDgObservationPort {
    Downstream(usize),
    Upstream(usize),
}

impl NsfThermoviscousDgObservationPort {
    pub const fn port(self) -> usize {
        match self { Self::Downstream(port) | Self::Upstream(port) => port }
    }

    fn assembly<'s, 'a, 'c, L: Lattice3<27>>(self,
        system: &'s NsfThermoviscousDg<'a, 'c, L>)
        -> Result<&'s ThermoviscousDg<'a, 'c>, RenderError>
    {
        match self {
            Self::Downstream(_) => Ok(system.load().system()),
            Self::Upstream(_) => system.upstream_load().map(|load| load.system())
                .ok_or_else(|| sizing("upstream observation requires its original complete acoustic assembly")),
        }
    }
}

/// A finite stream observing one attached duct while all participants continue.
/// A failed step leaves every physical owner unchanged. Observation failure
/// retains the accepted physical step; either failure poisons playback and
/// preserves its completed output prefix. Candidate allocation remains owned
/// by the original solvers; no allocation-free or real-time claim is implied.
pub struct NsfThermoviscousDgPerformance<'a, 'c, L: Lattice3<27>> {
    system: NsfThermoviscousDg<'a, 'c, L>,
    observation_target: NsfThermoviscousDgObservationPort,
    observation: ApertureObservation,
    controls: Vec<NsfDgDrive>,
    uniform_effort_bracket_pa: Option<[f64; 2]>,
    receiver: Option<BaffledPressure>,
    observer_gas: Option<GasPropagationReport>,
    reservoirs: Vec<ReservoirPressure>,
    terminal_flows: Vec<f64>,
    sample_rate_hz: u32,
    maximum_block: usize,
    gate: Arc<CancelGate>,
    last: Option<NsfThermoviscousDgFrame>,
    clock: Option<IntervalClock>,
    bandlimited: Option<BandlimitedObservation>,
    projected_observer: bool,
    output_samples: u64,
    output_cursor: u64,
    poisoned: bool,
}

impl<'a, 'c, L: Lattice3<27>> NsfThermoviscousDgPerformance<'a, 'c, L> {
    /// The native cold handoff inserts an interior field while retaining the
    /// exact original terminal load, fluid tiles, observation and sample clock.
    /// Move those already prepared surface owners, including source-bound gas
    /// kernels and common numerical padding. No source is inferred from a receipt.
    fn with_cold_observers(mut self, observers: NsfDgColdObservers) -> Result<Self, RenderError> {
        if self.gate.is_requested() { return Err(RenderError::Voice(AcousticRealizeError::Cancelled)); }
        if self.poisoned || self.output_cursor != 0 || self.system.accepted_steps() != 0
            || self.last.is_some() || self.observer_gas.is_some() || !self.reservoirs.is_empty()
            || self.bandlimited.is_some()
            || self.projected_observer != observers.projected_observer
            || self.receiver.is_some() != observers.receiver.is_some()
            || self.terminal_flows.len() != observers.terminal_flows.len()
        {
            return Err(sizing("cold exterior transfer requires the original unadvanced ports and observation clock"));
        }
        if let Some(bandlimited) = &observers.bandlimited {
            bandlimited.validate_cold_basis(
                self.system.load().duration_s(), self.sample_rate_hz, self.output_samples,
                self.terminal_flows.len(), observers.reservoirs.iter().map(|observer| observer.flows.len()),
            )?;
        }
        self.receiver = observers.receiver;
        self.observer_gas = observers.observer_gas;
        self.reservoirs = observers.reservoirs;
        self.terminal_flows = observers.terminal_flows;
        self.bandlimited = observers.bandlimited;
        Ok(self)
    }

    /// One physical interval per output sample. `observation_port` is the FE
    /// identity of an attached DG, not the external NSF connection or an ordinal.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_drives(system: NsfThermoviscousDg<'a, 'c, L>, observation_port: usize,
        observation: ApertureObservation, sample_rate_hz: u32, controls: Vec<NsfDgDrive>,
        maximum_block: usize, gate: Arc<CancelGate>) -> Result<Self, RenderError>
    {
        Self::new_with_drives_at(system, NsfThermoviscousDgObservationPort::Downstream(observation_port),
            observation, sample_rate_hz, controls, maximum_block, gate)
    }

    /// Observe either original complete assembly on the common physical clock.
    /// Both fields and every attached finite duct advance together regardless
    /// of which original pressure or computed microphone is selected.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_drives_at(system: NsfThermoviscousDg<'a, 'c, L>,
        target: NsfThermoviscousDgObservationPort, observation: ApertureObservation,
        sample_rate_hz: u32, controls: Vec<NsfDgDrive>, maximum_block: usize,
        gate: Arc<CancelGate>) -> Result<Self, RenderError>
    {
        if !same_clock(system.load().duration_s(), 1.0 / f64::from(sample_rate_hz)) {
            return Err(sizing("resolved complete-field playback requires its original matching clock"));
        }
        let output_samples = controls.len() as u64;
        Self::build(system, target, observation, sample_rate_hz, controls,
            output_samples, maximum_block, gate, None, false)
    }

    /// Project the original physical interval means onto an independent output
    /// clock using the existing conservative overlap owner. Controls must cover
    /// exactly `source_intervals_for` original intervals. This piecewise-constant
    /// projection is not a band-limited anti-alias filter; source and observer
    /// clocks need refinement, and shared output decimation remains available.
    #[allow(clippy::too_many_arguments)]
    pub fn new_resampled_with_drives(system: NsfThermoviscousDg<'a, 'c, L>, observation_port: usize,
        observation: ApertureObservation, output_rate_hz: u32, controls: Vec<NsfDgDrive>,
        output_samples: u64, maximum_block: usize, gate: Arc<CancelGate>) -> Result<Self, RenderError>
    {
        Self::new_resampled_with_drives_at(system,
            NsfThermoviscousDgObservationPort::Downstream(observation_port), observation,
            output_rate_hz, controls, output_samples, maximum_block, gate)
    }

    /// Select an original acoustic assembly while projecting its accepted
    /// interval means through the shared independent observation clock.
    #[allow(clippy::too_many_arguments)]
    pub fn new_resampled_with_drives_at(system: NsfThermoviscousDg<'a, 'c, L>,
        target: NsfThermoviscousDgObservationPort, observation: ApertureObservation,
        output_rate_hz: u32, controls: Vec<NsfDgDrive>, output_samples: u64,
        maximum_block: usize, gate: Arc<CancelGate>) -> Result<Self, RenderError>
    {
        let dt = system.load().duration_s();
        if controls.len() != source_intervals_for(dt, output_rate_hz, output_samples)? {
            return Err(sizing("resolved field controls must cover the original physical output window"));
        }
        if same_clock(dt, 1.0 / f64::from(output_rate_hz)) {
            let observer_dt = target.assembly(&system)?.prepared().duration_s();
            if dt.to_bits() == (1.0 / f64::from(output_rate_hz)).to_bits()
                && observer_dt.to_bits() == dt.to_bits()
            {
                return Self::new_with_drives_at(system, target, observation,
                    output_rate_hz, controls, maximum_block, gate);
            }
            return Self::build(system, target, observation, output_rate_hz,
                controls, output_samples, maximum_block, gate, None, true);
        }
        let clock = IntervalClock::new(dt, output_rate_hz, output_samples).map_err(sizing)?;
        Self::build(system, target, observation, output_rate_hz, controls,
            output_samples, maximum_block, gate, Some(clock), true)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(system: NsfThermoviscousDg<'a, 'c, L>, target: NsfThermoviscousDgObservationPort,
        observation: ApertureObservation, sample_rate_hz: u32, controls: Vec<NsfDgDrive>,
        output_samples: u64, maximum_block: usize, gate: Arc<CancelGate>,
        clock: Option<IntervalClock>, projected_observer: bool) -> Result<Self, RenderError>
    {
        if gate.is_requested() { return Err(RenderError::Voice(AcousticRealizeError::Cancelled)); }
        if system.accepted_steps() != 0 || sample_rate_hz == 0
            || !(1..=65_536).contains(&maximum_block) || controls.is_empty()
            || controls.len() as u64 > system.limits().maximum_steps
            || controls.len() as u64 > system.load().system().limits().maximum_steps
            || system.upstream_load().is_some_and(|load|
                controls.len() as u64 > load.system().limits().maximum_steps)
            || controls.len() != source_intervals_for(system.load().duration_s(), sample_rate_hz, output_samples)?
        {
            return Err(sizing("resolved field playback requires cold owners and a bounded complete control history"));
        }
        for &drive in &controls {
            if gate.is_requested() { return Err(RenderError::Voice(AcousticRealizeError::Cancelled)); }
            system.validate_drive(drive).map_err(physical)?;
        }
        let load = target.assembly(&system)?.load_at_port(target.port())
            .ok_or_else(|| sizing("resolved field observation must name an attached original duct"))?;
        let receiver = match observation {
            ApertureObservation::Inlet => None,
            ApertureObservation::TubeBaffled(location) => Some(if projected_observer {
                load.baffled_receiver_projected(sample_rate_hz, location)
            } else { load.baffled_receiver(sample_rate_hz, location) }.map_err(RenderError::Voice)?),
            _ => return Err(sizing("resolved field observation requires a duct inlet or its computed microphone")),
        };
        let terminal_flows = if receiver.is_some() { vec![0.0; load.terminal_ports().len()] }
            else { Vec::new() };
        if gate.is_requested() { return Err(RenderError::Voice(AcousticRealizeError::Cancelled)); }
        Ok(Self { system, observation_target: target, observation, controls,
            uniform_effort_bracket_pa: None, receiver,
            observer_gas: None, reservoirs: Vec::new(), terminal_flows, sample_rate_hz, maximum_block, gate,
            last: None, clock, bandlimited: None, projected_observer, output_samples, output_cursor: 0, poisoned: false })
    }

    /// Add one causal bandlimited observer after all original surfaces and gas
    /// paths are attached. The selected inlet pressure, every terminal flow and
    /// every selected reservoir tile use the SAME fractional phase and delay
    /// before their distinct Rayleigh receivers. Controls and mechanics retain
    /// the original physical clock and complete finite source history.
    /// Zero prehistory and the explicit filter latency remain in the output;
    /// neither future source intervals nor an automatic tail are appended.
    pub fn with_bandlimited_observation(mut self, policy: BandlimitedObservationPolicy)
        -> Result<Self, RenderError>
    {
        if self.gate.is_requested() {
            return Err(RenderError::Voice(AcousticRealizeError::Cancelled));
        }
        if self.poisoned || self.output_cursor != 0 || self.system.accepted_steps() != 0
            || self.last.is_some() || self.bandlimited.is_some()
        {
            return Err(sizing("bandlimited field observation requires one cold attachment after all physical observers"));
        }
        let bandlimited = BandlimitedObservation::new(
            self.system.load().duration_s(), self.sample_rate_hz, self.output_samples,
            self.terminal_flows.len(), self.reservoirs.iter().map(|observer| observer.flows.len()), policy,
            &mut || self.gate.is_requested(),
        ).map_err(|error| if self.gate.is_requested() {
            RenderError::Voice(AcousticRealizeError::Cancelled)
        } else { error })?;
        if self.gate.is_requested() {
            return Err(RenderError::Voice(AcousticRealizeError::Cancelled));
        }
        self.bandlimited = Some(bandlimited);
        Ok(self)
    }

    /// The actual common filter and its source-bound latency/band metadata.
    pub fn bandlimited_observation(&self) -> Option<&BandlimitedResampler> {
        self.bandlimited.as_ref().map(BandlimitedObservation::resampler)
    }

    /// Add the original resolved escape tiles to the selected duct microphone.
    /// Multiple original apertures require `with_reservoir_observation_at` so
    /// independently prescribed supply tiles cannot be selected implicitly.
    pub fn with_reservoir_observation(self, input: ReservoirObservation) -> Result<Self, RenderError> {
        if matches!(self.observation_target, NsfThermoviscousDgObservationPort::Upstream(_)) {
            return Err(sizing("resolved escape observation requires the downstream exterior"));
        }
        if self.system.zone().reservoir_aperture_count() != 1 {
            return Err(sizing("select the observed reservoir explicitly when multiple apertures exist"));
        }
        self.with_reservoir_observation_at(0, input)
    }

    /// Observe one explicitly placed escape aperture using its accepted signed
    /// tile flows, original propagation paths and the shared observation clock.
    /// A reciprocally loaded mouth retains its primary DG exterior and exact
    /// reaction placement. Unloaded apertures remain one-way observations.
    /// All selected surfaces share the original geometry and storage allowance;
    /// gas propagation must be attached after the last surface is selected.
    pub fn with_reservoir_observation_at(mut self, aperture: usize,
        input: ReservoirObservation) -> Result<Self, RenderError>
    {
        if self.bandlimited.is_some() {
            return Err(sizing("attach reservoir surfaces before the bandlimited filter"));
        }
        if matches!(self.observation_target, NsfThermoviscousDgObservationPort::Upstream(_)) {
            return Err(sizing("resolved escape observation requires the downstream exterior"));
        }
        if self.poisoned || self.system.accepted_steps() != 0 || self.observer_gas.is_some()
            || self.reservoirs.iter().any(|observer| observer.aperture == aperture)
            || self.gate.is_requested()
            || !input.origin_m.iter().chain([input.angle_rad].iter()).all(|x| x.is_finite())
        {
            return Err(sizing("reservoir observation needs a unique cold finite placement before gas preparation"));
        }
        let reaction = self.system.reservoir_radiation_at(aperture);
        if reaction.is_some() && self.observation_port() != self.system.load().system().port() {
            return Err(sizing("joint reservoir observation requires its primary duct's original shared exterior"));
        }
        let load = self.system.load().system().load_at_port(self.observation_port())
            .ok_or_else(|| sizing("resolved field microphone lost its original duct"))?;
        let observer = ReservoirPressure::prepare(
            self.system.zone(), self.system.reference_gas(), load, self.observation,
            self.sample_rate_hz, aperture, input, reaction, &self.reservoirs, &self.gate,
        )?;
        self.reservoirs.push(observer);
        Ok(self)
    }

    /// Retain the selected duct's original exterior gas propagation on every
    /// microphone path, including attenuation, phase and causal travel time.
    /// Duct outlets and selected escapes share the one supplied preparation
    /// budget and align only numerical padding; each physical path is retained.
    pub fn with_observer_gas(mut self, propagation: &GasPropagation) -> Result<Self, RenderError> {
        if self.bandlimited.is_some() {
            return Err(sizing("attach material gas observation before the bandlimited filter"));
        }
        if self.poisoned || self.system.accepted_steps() != 0 || self.observer_gas.is_some() {
            return Err(sizing("resolved field atmosphere requires one cold microphone attachment"));
        }
        let ApertureObservation::TubeBaffled(location) = self.observation else {
            return Err(sizing("resolved field atmosphere requires an exterior microphone"));
        };
        let load = self.observation_target.assembly(&self.system)?.load_at_port(self.observation_port())
            .ok_or_else(|| sizing("resolved field microphone lost its original duct"))?;
        let (receiver, report) = if self.projected_observer {
            load.baffled_receiver_projected_with_gas(self.sample_rate_hz, location, propagation, &self.gate)
        } else { load.baffled_receiver_with_gas(self.sample_rate_hz, location, propagation, &self.gate) }
            .map_err(RenderError::Voice)?;
        let (receiver, report, reservoir_receivers) = reservoir::prepare_gas_observers(
            load, receiver, report, &self.reservoirs, propagation,
            self.sample_rate_hz, location.position_m, &self.gate,
        )?;
        self.receiver = Some(receiver);
        self.observer_gas = Some(report);
        for (reservoir, (receiver, report)) in self.reservoirs.iter_mut().zip(reservoir_receivers) {
            reservoir.receiver = receiver;
            reservoir.gas = Some(report);
        }
        Ok(self)
    }

    pub const fn system(&self) -> &NsfThermoviscousDg<'a, 'c, L> { &self.system }
    pub fn drive_history(&self) -> &[NsfDgDrive] { &self.controls }
    pub const fn last_frame(&self) -> Option<&NsfThermoviscousDgFrame> { self.last.as_ref() }
    pub const fn observation_port(&self) -> usize { self.observation_target.port() }
    pub const fn observation_target(&self) -> NsfThermoviscousDgObservationPort { self.observation_target }
    pub const fn observation(&self) -> ApertureObservation { self.observation }
    pub fn baffled_receiver(&self) -> Option<&BaffledPressure> { self.receiver.as_ref() }
    pub fn observer_gas(&self) -> Option<&GasPropagationReport> { self.observer_gas.as_ref() }
    /// Number of explicitly observed original escape apertures.
    pub fn reservoir_observation_count(&self) -> usize { self.reservoirs.len() }
    /// Explicit placement for an original aperture identity.
    pub fn reservoir_observation_at(&self, aperture: usize) -> Option<ReservoirObservation> {
        self.reservoirs.iter().find(|observer| observer.aperture == aperture).map(|observer| observer.input)
    }
    /// Actual shared per-tile receiver for one original aperture identity.
    pub fn reservoir_receiver_at(&self, aperture: usize) -> Option<&BaffledTilePressure> {
        self.reservoirs.iter().find(|observer| observer.aperture == aperture).map(|observer| &observer.receiver)
    }
    /// Original material law and aligned numerical padding for one aperture.
    pub fn reservoir_observer_gas_at(&self, aperture: usize) -> Option<&GasPropagationReport> {
        self.reservoirs.iter().find(|observer| observer.aperture == aperture)
            .and_then(|observer| observer.gas.as_ref())
    }
    /// Singular view; multiple selections require explicit identity.
    pub fn reservoir_observation(&self) -> Option<ReservoirObservation> {
        let [observer] = self.reservoirs.as_slice() else { return None; };
        Some(observer.input)
    }
    pub fn reservoir_observation_aperture(&self) -> Option<usize> {
        let [observer] = self.reservoirs.as_slice() else { return None; };
        Some(observer.aperture)
    }
    pub fn reservoir_receiver(&self) -> Option<&BaffledTilePressure> {
        let [observer] = self.reservoirs.as_slice() else { return None; };
        Some(&observer.receiver)
    }
    pub fn reservoir_observer_gas(&self) -> Option<&GasPropagationReport> {
        let [observer] = self.reservoirs.as_slice() else { return None; };
        observer.gas.as_ref()
    }
    pub fn cancellation_gate(&self) -> &CancelGate { &self.gate }
    pub fn remaining_samples(&self) -> u64 { self.output_samples - self.output_cursor }

    fn advance_source(&mut self) -> Result<(), RenderError> {
        let drive = *self.controls.get(self.system.accepted_steps() as usize)
            .ok_or_else(|| sizing("resolved complete-field source history is exhausted"))?;
        let frame = match self.uniform_effort_bracket_pa {
            Some(bracket) => self.system.step_with_uniform_effort(drive, bracket, &self.gate),
            None => self.system.step_with_drive(drive, &self.gate),
        }.map_err(physical)?;
        self.last = Some(frame);
        Ok(())
    }

    fn accumulate(&mut self, weight: f64) -> Result<f64, RenderError> {
        let system = self.observation_target.assembly(&self.system)?;
        let frame = system.last_frame().ok_or_else(|| sizing("resolved acoustic field has no accepted interval"))?;
        let port = self.observation_port();
        let pressure = if port == system.port() { frame.mean_pressure_pa }
            else { frame.additional_ducts.iter().find(|duct| duct.port == port)
                .ok_or_else(|| sizing("resolved acoustic field omitted its observed duct"))?.mean_pressure_pa };
        if self.receiver.is_some() {
            let terminals = system.load_at_port(port)
                .ok_or_else(|| sizing("resolved field microphone lost its original duct"))?.last_terminal_frames();
            if terminals.is_empty() || terminals.len() != self.terminal_flows.len() {
                return Err(sizing("resolved field microphone requires every original terminal flow"));
            }
            for (flow, terminal) in self.terminal_flows.iter_mut().zip(terminals) {
                *flow += weight * terminal.outward_flow_m3_s;
            }
        }
        if !self.reservoirs.is_empty() {
            let accepted = &self.last.as_ref()
                .ok_or_else(|| sizing("resolved escape observation has no accepted interval"))?.reservoir_flows;
            for reservoir in &mut self.reservoirs { reservoir.accumulate(accepted, weight)?; }
        }
        Ok(weight * pressure)
    }

    fn advance(&mut self) -> Result<f64, RenderError> {
        if self.gate.is_requested() { return Err(RenderError::Voice(AcousticRealizeError::Cancelled)); }
        self.terminal_flows.fill(0.0);
        for reservoir in &mut self.reservoirs { reservoir.flows.fill(0.0); }
        let pressure = if self.bandlimited.is_some() {
            self.advance_bandlimited()?
        } else if let Some(clock) = self.clock {
            let (mut cursor, end) = clock.output_bounds(self.output_cursor).map_err(sizing)?;
            let mut pressure = 0.0;
            while cursor < end {
                while self.last.is_none() || clock.source_end(self.system.accepted_steps()) <= cursor {
                    self.advance_source()?;
                }
                let (weight, next) = clock.overlap(cursor, end, self.system.accepted_steps()).map_err(sizing)?;
                pressure += self.accumulate(weight)?;
                cursor = next;
            }
            pressure
        } else {
            self.advance_source()?;
            self.accumulate(1.0)?
        };
        let mut pressure = if let Some(receiver) = &mut self.receiver {
            receiver.step_trace(&self.terminal_flows)
                .map_err(|error| RenderError::Voice(AcousticRealizeError::Nonlinear(error)))?
        } else { pressure };
        for reservoir in &mut self.reservoirs {
            pressure += reservoir.receiver.step_trace_with_cancel(
                &reservoir.flows, &mut || self.gate.is_requested(),
            ).map_err(|error| RenderError::Voice(AcousticRealizeError::Nonlinear(error)))?;
        }
        if !pressure.is_finite() { return Err(sizing("resolved field observation produced nonfinite pressure")); }
        self.output_cursor += 1;
        Ok(pressure)
    }

    fn advance_bandlimited(&mut self) -> Result<f64, RenderError> {
        let required = self.bandlimited.as_ref().expect("bound field source filter")
            .required_source_intervals()?;
        while (self.system.accepted_steps() as usize) < required {
            self.advance_source()?;
            self.terminal_flows.fill(0.0);
            for reservoir in &mut self.reservoirs { reservoir.flows.fill(0.0); }
            let pressure = self.accumulate(1.0)?;
            self.bandlimited.as_mut().expect("bound field source filter").push_source(
                pressure, &self.terminal_flows,
                self.reservoirs.iter().map(|observer| observer.flows.as_slice()),
            )?;
        }
        let values = self.bandlimited.as_mut().expect("bound field source filter").render_next()?;
        let pressure = values[0];
        let mut next = 1 + self.terminal_flows.len();
        self.terminal_flows.copy_from_slice(&values[1..next]);
        for reservoir in &mut self.reservoirs {
            let end = next + reservoir.flows.len();
            reservoir.flows.copy_from_slice(&values[next..end]);
            next = end;
        }
        // advance() publishes its output cursor only after the original
        // receivers succeed, retaining this owner's accepted-prefix semantics.
        Ok(pressure)
    }
}

impl<L: Lattice3<27>> PressureRenderer for NsfThermoviscousDgPerformance<'_, '_, L> {
    fn samples_rendered(&self) -> u64 { self.output_cursor }
    fn max_block_len(&self) -> usize { self.maximum_block }
    fn validate_sample_rate(&self, rate: u32) -> Result<(), RenderError> {
        self.validate_sample_count(0)?;
        if rate != self.sample_rate_hz { return Err(sizing("resolved field pressure uses its admitted observer clock")); }
        Ok(())
    }
    fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError> {
        if self.poisoned { return Err(RenderError::Poisoned); }
        if samples > self.remaining_samples() { return Err(sizing("resolved field output exceeds its finite history")); }
        Ok(())
    }
    fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError> {
        self.validate_sample_count(output.len() as u64)?;
        if output.is_empty() { return Err(RenderError::EmptyBlock); }
        if output.len() > self.maximum_block { return Err(sizing("resolved field callback exceeds its declared capacity")); }
        for slot in output {
            match self.advance() {
                Ok(value) => *slot = value,
                Err(error) => { self.poisoned = true; return Err(error); }
            }
        }
        Ok(())
    }
}
