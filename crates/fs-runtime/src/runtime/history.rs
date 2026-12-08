//! Delayed, held and multi-rate probe readouts over `fs-control` history channels.
//!
//! [`AssemblyRuntime::set_probe_history`] attaches a [`HistoryChannelSpec`] to
//! one probe. The runtime then samples that probe's raw value into the channel
//! at the endpoint of every completed [`AssemblyRuntime::step`] interval when a
//! sampling tick is due, and every read reports the channel's readout at
//! `now - delay_s` instead of the raw value. Sampling and reading allocate
//! nothing; checkpoints capture and restore the channel with the kernel.

use fs_control::history::{HistoryBuffer, HistoryChannelSpec};

use super::{AssemblyRuntime, err};
use crate::descriptor::RuntimeRefusal;

/// One probe's history channel and the scratch its raw sample is read into.
pub(crate) struct ProbeHistory {
    pub(crate) buffer: HistoryBuffer,
    pub(crate) raw: Vec<f64>,
}

impl ProbeHistory {
    /// A channel holding `buffer`, with raw-sample scratch of its width.
    pub(crate) fn new(buffer: HistoryBuffer) -> Self {
        let raw = vec![0.0; buffer.spec().dim()];
        Self { buffer, raw }
    }

    /// Insert the raw value evaluated at `t_s` when a tick is due.
    fn sample(&mut self, t_s: f64) -> Result<(), String> {
        if !self.buffer.is_due(t_s) {
            return Ok(());
        }
        if self.raw.iter().any(|x| !x.is_finite()) {
            return Err(format!("non-finite raw probe value at {t_s} s"));
        }
        self.buffer
            .advance_tick(t_s)
            .and_then(|_| self.buffer.insert(t_s, &self.raw))
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    /// The readout at `now_s - delay_s`; NaN when it cannot be represented.
    pub(crate) fn read(&self, now_s: f64, dst: &mut [f64]) {
        if self.buffer.read_delayed(now_s, dst).is_err() {
            dst.fill(f64::NAN);
        }
    }
}

impl AssemblyRuntime {
    /// Attach a delayed, held or multi-rate history channel to probe `index`,
    /// or detach it with `None`.
    ///
    /// The channel starts with the probe's raw value at the current time; a
    /// tick due now is taken by that sample. After each completed
    /// [`Self::step`], the raw value at the interval's endpoint is inserted
    /// whenever a tick is due (every interval when `interval_s` is zero). All
    /// reads, including [`Self::render_f32`], then report the readout at
    /// `now - delay_s` in the channel's mode. Endpoints are the time stamps,
    /// so an exact delay needs `delay_s / dt + 2` retained samples.
    /// The snapshot descriptor is unchanged. Re-attaching restarts the channel.
    ///
    /// # Errors
    /// An unknown probe, a channel width other than the probe's length, or a
    /// non-finite raw value now. A refusal changes nothing.
    pub fn set_probe_history(
        &mut self,
        index: usize,
        spec: Option<HistoryChannelSpec>,
    ) -> Result<(), RuntimeRefusal> {
        let probe = self
            .probes
            .get(index)
            .ok_or_else(|| err("unknown-probe", "configure", format!("idx {index}")))?;
        let Some(spec) = spec else {
            self.probes[index].history = None;
            return Ok(());
        };
        if spec.dim() != probe.len {
            return Err(err(
                "probe-history-width",
                "configure",
                format!("channel dim {} for probe length {}", spec.dim(), probe.len),
            ));
        }
        let mut raw = vec![0.0; probe.len];
        self.eval_raw(probe, &mut raw);
        let now = self.system.time_s();
        let mut buffer = HistoryBuffer::new(spec, now, &raw)
            .map_err(|e| err("probe-history-refused", "configure", e.to_string()))?;
        if buffer.is_due(now) {
            buffer
                .advance_tick(now)
                .map_err(|e| err("probe-history-refused", "configure", e.to_string()))?;
        }
        self.probes[index].history = Some(ProbeHistory { buffer, raw });
        Ok(())
    }

    /// The history channel attached to probe `index`, if any.
    #[must_use]
    pub fn probe_history(&self, index: usize) -> Option<&HistoryBuffer> {
        self.probes
            .get(index)
            .and_then(|probe| probe.history.as_ref())
            .map(|history| &history.buffer)
    }

    /// Sample every attached channel at the current endpoint, without allocating.
    pub(super) fn sample_probe_histories(&mut self) -> Result<(), String> {
        let now = self.system.time_s();
        for index in 0..self.probes.len() {
            let Some(mut history) = self.probes[index].history.take() else {
                continue;
            };
            self.eval_raw(&self.probes[index], &mut history.raw);
            let sampled = history.sample(now);
            self.probes[index].history = Some(history);
            sampled.map_err(|why| format!("probe {index}: {why}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use fs_control::history::{HistoryInterp, HistoryPosition};
    use fs_ports::PortKind;
    use fs_system::elements::{ControlledSource, Mass, Motion, SourceAccount};
    use fs_system::{NodeId, System, SystemBuilder};

    use super::*;
    use crate::descriptor::ProbeDescriptor;
    use crate::runtime::ProbeBinding;

    const DT: f64 = 1.0e-3;

    /// A 2 kg mass pushed by a force that changes every 4 ms.
    fn pushed_mass() -> (System, NodeId) {
        let kind = PortKind::MechanicalForceVelocity;
        let mut builder = SystemBuilder::new();
        let mass = builder
            .add_with_tangent(
                "m",
                Mass::new(2.0).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let source = builder
            .add_with_tangent(
                "f",
                ControlledSource::effort(kind),
                SourceAccount::default(),
            )
            .unwrap();
        builder
            .common_flow(
                builder.port(mass, "p").unwrap(),
                &[builder.port(source, "p").unwrap()],
            )
            .unwrap();
        builder
            .boundary(
                builder.port(source, "command").unwrap(),
                Box::new(|t0, _, values| {
                    let k = (t0 / DT).round() as i64;
                    values[0] = [1.0, -0.5, 2.0, 0.0, -1.25][(k / 4 % 5) as usize];
                }),
            )
            .unwrap();
        (builder.seal().unwrap(), mass)
    }

    fn descriptor(name: &str) -> ProbeDescriptor {
        ProbeDescriptor {
            index: 0,
            name: name.to_owned(),
            kind: "field-quantity".to_owned(),
            target: "m".to_owned(),
            quantity: "velocity".to_owned(),
            unit: "m/s".to_owned(),
            dims: [1, 0, -1, 0, 0, 0],
            offset: 0,
            len: 1,
            shape: Vec::new(),
        }
    }

    /// Two probes on the same velocity: raw (0) and one to attach a history to (1).
    fn runtime() -> AssemblyRuntime {
        let (system, mass) = pushed_mass();
        let probes = ["raw", "delayed"]
            .map(|name| ProbeBinding {
                descriptor: descriptor(name),
                reader: Box::new(move |system: &System, out: &mut [f64]| {
                    out[0] = system
                        .state::<Motion>(mass)
                        .map_or(f64::NAN, |m| m.velocity_m_s);
                }),
            })
            .into();
        AssemblyRuntime::from_system("history", system, Vec::new(), probes, 7).unwrap()
    }

    fn read(runtime: &AssemblyRuntime) -> [f64; 2] {
        let mut out = [f64::NAN; 2];
        assert_eq!(runtime.read_probes(&mut out).unwrap(), 2);
        out
    }

    #[test]
    fn history_delays_a_probe_by_whole_steps_exactly() {
        let mut runtime = runtime();
        let spec = HistoryChannelSpec::new(1, 6, 3.0 * DT, 0.0, 0.0, HistoryInterp::ZeroOrderHold)
            .unwrap();
        runtime.set_probe_history(1, Some(spec)).unwrap();
        assert_eq!(runtime.probe_history(1).unwrap().retained(), 1);
        assert!(runtime.probe_history(0).is_none());
        let mut raw = vec![read(&runtime)[0]];
        for n in 1usize..=60 {
            runtime.step(DT).unwrap();
            let [now, delayed] = read(&runtime);
            raw.push(now);
            // Endpoint n reads the raw value at endpoint n - 3 (or the start).
            assert_eq!(delayed, raw[n.saturating_sub(3)], "endpoint {n}");
        }
        assert!(
            raw.windows(2).any(|w| w[0] != w[1]),
            "the force moved the mass"
        );
        let history = runtime.probe_history(1).unwrap();
        assert!(history.is_full());
        assert_eq!(
            history.position_of(runtime.time_s() - 3.0 * DT).unwrap(),
            HistoryPosition::Within
        );
        // Detaching restores the raw readout.
        runtime.set_probe_history(1, None).unwrap();
        let [now, plain] = read(&runtime);
        assert_eq!(now, plain);
    }

    #[test]
    fn history_holds_a_slow_probe_between_its_ticks() {
        // 250 Hz probe on 1 ms runtime steps: held between ticks, phase exact.
        let mut runtime = runtime();
        let spec = HistoryChannelSpec::new(1, 3, 0.0, 4.0 * DT, 0.0, HistoryInterp::ZeroOrderHold)
            .unwrap();
        runtime.set_probe_history(1, Some(spec)).unwrap();
        let mut held = read(&runtime)[0];
        let mut ticks = 1;
        for n in 1..=100 {
            runtime.step(DT).unwrap();
            let [now, reading] = read(&runtime);
            if n % 4 == 0 {
                held = now;
                ticks += 1;
            }
            assert_eq!(reading, held, "endpoint {n}");
        }
        assert_eq!(ticks, 26);
        let last = runtime.probe_history(1).unwrap().last_tick_s();
        assert!((last - 100.0 * DT).abs() <= 1e-15, "{last}");
    }

    #[test]
    fn history_rewinds_with_checkpoints_and_replays_exactly() {
        let mut runtime = runtime();
        let spec =
            HistoryChannelSpec::new(1, 8, 2.5 * DT, 0.0, 0.0, HistoryInterp::Linear).unwrap();
        runtime.set_probe_history(1, Some(spec)).unwrap();
        for _ in 0..10 {
            runtime.step(DT).unwrap();
        }
        let checkpoint = runtime.checkpoint().unwrap();
        let mut first = Vec::new();
        for _ in 0..20 {
            runtime.step(DT).unwrap();
            first.push(read(&runtime)[1].to_bits());
        }
        let mut words = Vec::new();
        runtime.probe_history(1).unwrap().encode_words(&mut words);
        runtime.restore(&checkpoint).unwrap();
        let mut second = Vec::new();
        for _ in 0..20 {
            runtime.step(DT).unwrap();
            second.push(read(&runtime)[1].to_bits());
        }
        assert_eq!(first, second);
        let mut again = Vec::new();
        runtime.probe_history(1).unwrap().encode_words(&mut again);
        assert_eq!(words, again);
        // A checkpoint taken without a channel detaches one attached later.
        let mut plain = self::runtime();
        let bare = plain.checkpoint().unwrap();
        plain.set_probe_history(1, Some(spec)).unwrap();
        plain.restore(&bare).unwrap();
        assert!(plain.probe_history(1).is_none());
        let [now, delayed] = read(&plain);
        assert_eq!(now, delayed);
    }

    #[test]
    fn history_refuses_bad_attachments_and_halts_on_unrecordable_samples() {
        let mut runtime = runtime();
        let wide = HistoryChannelSpec::new(2, 4, 0.0, 0.0, 0.0, HistoryInterp::Linear).unwrap();
        assert_eq!(
            runtime.set_probe_history(1, Some(wide)).unwrap_err().code,
            "probe-history-width"
        );
        let spec = HistoryChannelSpec::new(1, 4, 0.0, 0.0, 0.0, HistoryInterp::Linear).unwrap();
        assert_eq!(
            runtime.set_probe_history(9, Some(spec)).unwrap_err().code,
            "unknown-probe"
        );
        assert!(runtime.probe_history(1).is_none());

        // A probe whose raw value turns non-finite halts a runtime that records it.
        let (system, mass) = pushed_mass();
        let probes = vec![ProbeBinding {
            descriptor: descriptor("fragile"),
            reader: Box::new(move |system: &System, out: &mut [f64]| {
                let v = system
                    .state::<Motion>(mass)
                    .map_or(f64::NAN, |m| m.velocity_m_s);
                out[0] = if system.time_s() > 2.5 * DT {
                    f64::NAN
                } else {
                    v
                };
            }),
        }];
        let mut fragile =
            AssemblyRuntime::from_system("fragile", system, Vec::new(), probes, 7).unwrap();
        fragile.set_probe_history(0, Some(spec)).unwrap();
        fragile.step(DT).unwrap();
        fragile.step(DT).unwrap();
        let refusal = fragile.step(DT).unwrap_err();
        assert_eq!(refusal.code, "probe-history-refused");
        assert!(fragile.is_halted());
        // Attaching to a probe that reads non-finite now is refused and
        // changes nothing: the old channel and its samples are still there.
        let mut before = Vec::new();
        fragile.probe_history(0).unwrap().encode_words(&mut before);
        assert_eq!(
            fragile.set_probe_history(0, Some(spec)).unwrap_err().code,
            "probe-history-refused"
        );
        let mut after = Vec::new();
        fragile.probe_history(0).unwrap().encode_words(&mut after);
        assert_eq!(before, after);
    }
}
