//! A thermocouple sees impact heat only during post-impact elapsed time.

#![allow(clippy::float_cmp)]

use fs_ports::component::{Class, Component, PortSpec, PortTangent, Proposal};
use fs_system::SystemBuilder;
use fs_system::elements::{BouncingBody, BouncingState, ElementError, HeatCapacity};

use super::*;

const INITIAL_K: f64 = 300.0;
const TAU_S: f64 = 0.2;

// A smooth thermal storage deliberately retaining Component's default refusal
// of instantaneous heat; the production phase-change owners accept it now.
struct RateOnlyCapacity(HeatCapacity);

impl Component for RateOnlyCapacity {
    type State = f64;
    type Error = ElementError;

    fn ports(&self) -> &[PortSpec] {
        self.0.ports()
    }

    fn class(&self) -> Class {
        self.0.class()
    }

    fn stored_energy_j(&self, state: &f64) -> Result<f64, ElementError> {
        self.0.stored_energy_j(state)
    }

    fn propose(
        &self,
        old: &f64,
        dt: f64,
        inputs: &[f64],
        new: &mut f64,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        self.0.propose(old, dt, inputs, new, outputs, cx)
    }
}

impl PortTangent for RateOnlyCapacity {
    fn jvp(
        &self,
        old: &f64,
        dt: f64,
        inputs: &[f64],
        seeds: &[f64],
        slots: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        self.0.jvp(old, dt, inputs, seeds, slots, cx)
    }

    fn vjp(
        &self,
        old: &f64,
        dt: f64,
        inputs: &[f64],
        seeds: &[f64],
        slots: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        self.0.vjp(old, dt, inputs, seeds, slots, cx)
    }
}

fn impact_runtime(height_m: f64, refuse_heat: bool) -> AssemblyRuntime {
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.5).unwrap(),
            BouncingState::new(height_m, -2.0),
        )
        .unwrap();
    let anvil = builder
        .add_with_tangent("anvil", HeatCapacity::new(2.0).unwrap(), INITIAL_K)
        .unwrap();
    let motion = builder.port(ball, "p").unwrap();
    let heat = builder.port(ball, "heat").unwrap();
    let anvil_heat = builder.port(anvil, "heat").unwrap();
    builder
        .boundary(motion, Box::new(|_, _, out| out[0] = 0.0))
        .unwrap();
    if refuse_heat {
        // This receiver cannot absorb an instantaneous heat impulse. The
        // independently heated anvil makes a prematurely published lag visible.
        let receiver = builder
            .add_with_tangent(
                "pcm",
                RateOnlyCapacity(HeatCapacity::new(1000.0).unwrap()),
                290.0,
            )
            .unwrap();
        let receiver_heat = builder.port(receiver, "heat").unwrap();
        builder.bond(heat, receiver_heat).unwrap();
        builder
            .boundary(anvil_heat, Box::new(|_, _, out| out[0] = 4.0))
            .unwrap();
    } else {
        builder.bond(heat, anvil_heat).unwrap();
    }
    let mut system = builder.seal().unwrap();
    assert!(system.guess(heat, &[if refuse_heat { 290.0 } else { INITIAL_K }]));
    let descriptors = ["lagged", "raw"]
        .into_iter()
        .enumerate()
        .map(|(index, name)| ProbeDescriptor {
            index,
            name: name.to_owned(),
            kind: "thermocouple".to_owned(),
            target: "anvil".to_owned(),
            quantity: "temperature".to_owned(),
            unit: "K".to_owned(),
            dims: [0, 0, 0, 1, 0, 0],
            offset: index,
            len: 1,
            shape: Vec::new(),
        })
        .collect();
    let probes = vec![
        ResolvedProbe {
            offset: 0,
            len: 1,
            target: ProbeTarget::ScalarState(anvil),
            lag: Some(ThermocoupleLag {
                time_constant_s: TAU_S,
                temperature_k: INITIAL_K,
            }),
            history: None,
        },
        ResolvedProbe {
            offset: 1,
            len: 1,
            target: ProbeTarget::ScalarState(anvil),
            lag: None,
            history: None,
        },
    ];
    let mut runtime = AssemblyRuntime::build(
        "impact-thermocouple".to_owned(),
        system,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        descriptors,
        probes,
        2,
        58,
        BlockPrecision::F64,
        Vec::new(),
    );
    runtime
        .set_event_config(EventSetConfig {
            time_tolerance_s: 1.0e-12,
            max_bisections: 64,
        })
        .unwrap();
    runtime
}

fn temperatures(runtime: &AssemblyRuntime) -> [f64; 2] {
    let mut values = [f64::NAN; 2];
    runtime.read_probes(&mut values).unwrap();
    values
}

#[test]
fn thermocouple_hybrid_interval_uses_pre_reset_endpoint_temperature() {
    let mut whole = impact_runtime(0.5, false);
    let mut split = impact_runtime(0.5, false);

    // The ball reaches the floor at 0.25 s and deposits 1.5 J in a 2 J/K
    // anvil. The lag cannot react to that 0.75 K jump before the impact.
    split.step(0.25).unwrap();
    assert_eq!(temperatures(&split), [INITIAL_K, INITIAL_K + 0.75]);
    split.step(0.25).unwrap();
    whole.step(0.5).unwrap();
    let expected = INITIAL_K + 0.75 * (1.0 - (-0.25 / TAU_S).exp());
    for runtime in [&whole, &split] {
        let [lagged, raw] = temperatures(runtime);
        assert!((lagged - expected).abs() < 1.0e-11);
        assert_eq!(raw, INITIAL_K + 0.75);
        assert_eq!(runtime.time_s(), 0.5);
        assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-11);
    }
    assert_eq!(temperatures(&whole), temperatures(&split));
}

#[test]
fn thermocouple_reset_at_entry_advances_only_over_the_requested_interval() {
    let mut runtime = impact_runtime(0.0, false);
    runtime.step(0.25).unwrap();
    let expected = INITIAL_K + 0.75 * (1.0 - (-0.25 / TAU_S).exp());
    let [lagged, raw] = temperatures(&runtime);
    assert!((lagged - expected).abs() < 1.0e-11);
    assert_eq!(raw, INITIAL_K + 0.75);
    assert_eq!(runtime.time_s(), 0.25);
    assert_eq!(runtime.steps(), 1);
}

#[test]
fn thermocouple_discards_provisional_lag_when_reset_heat_is_refused() {
    let mut runtime = impact_runtime(0.5, true);
    runtime.step(0.125).unwrap();
    let before = temperatures(&runtime);
    assert!(before[0] > INITIAL_K && before[0] < before[1]);
    let ledger = runtime.ledger().clone();
    let steps = runtime.steps();
    // The tentative pre-impact interval heats the observed anvil further,
    // but failure of the separate impulse receiver rolls that entire step back.
    assert_eq!(
        runtime.step(0.375).unwrap_err().code,
        "kernel-event-refused"
    );
    assert!(runtime.is_halted());
    assert_eq!(runtime.time_s(), 0.125);
    assert_eq!(runtime.steps(), steps);
    assert_eq!(temperatures(&runtime), before);
    assert_eq!(runtime.ledger(), &ledger);
}
