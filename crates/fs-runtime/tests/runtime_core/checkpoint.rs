use super::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

fn snapshot_bits(runtime: &AssemblyRuntime) -> Vec<u64> {
    let mut values = vec![0.0; runtime.snapshot_len()];
    runtime.read_probes(&mut values).unwrap();
    values.into_iter().map(f64::to_bits).collect()
}

#[test]
fn checkpoint_restores_pending_and_latched_inputs_separately() {
    let descriptor = AssemblyRuntime::load(FORCED_FSIM, &[STEEL_PACK], None)
        .unwrap()
        .inputs()[0]
        .clone();
    let live = Arc::new(AtomicU64::new(0));
    let boundary = Arc::clone(&live);
    let mut builder = fs_system::SystemBuilder::new();
    let mass = builder
        .add_with_tangent(
            "mass",
            fs_system::elements::Mass::new(1.0).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    builder
        .boundary(
            builder.port(mass, "p").unwrap(),
            Box::new(move |_, _, out| {
                out[0] = f64::from_bits(boundary.load(Ordering::Relaxed));
            }),
        )
        .unwrap();
    let mut runtime = AssemblyRuntime::from_system(
        "checkpoint inputs",
        builder.seal().unwrap(),
        vec![fs_runtime::InputBinding {
            descriptor,
            cell: Arc::clone(&live),
        }],
        vec![],
        7,
    )
    .unwrap();
    runtime.step(0.1).unwrap();
    runtime.set_input(0, -5.0).unwrap();
    let saved = runtime.checkpoint().unwrap();
    assert_eq!(live.load(Ordering::Relaxed), 10.0_f64.to_bits());
    runtime.step(0.1).unwrap();
    let expected = runtime.ledger_json();
    runtime.set_input(0, 42.0).unwrap();
    runtime.step(0.1).unwrap();
    runtime.restore(&saved).unwrap();
    assert_eq!(live.load(Ordering::Relaxed), 10.0_f64.to_bits());
    runtime.step(0.1).unwrap();
    assert_eq!(live.load(Ordering::Relaxed), (-5.0_f64).to_bits());
    assert_eq!(runtime.ledger_json(), expected);
}

#[test]
fn checkpoint_replays_after_a_refusal_and_is_reusable() {
    let mut runtime = AssemblyRuntime::load(FORCED_FSIM, &[STEEL_PACK], None).unwrap();
    for _ in 0..20 {
        runtime.step(0.001).unwrap();
    }
    runtime.set_input_by_name("load", -5.0).unwrap();
    let saved = runtime.checkpoint().unwrap();
    let initial = snapshot_bits(&runtime);
    assert!(!saved.is_halted());
    assert_eq!(saved.time_s(), runtime.time_s());
    assert_eq!(saved.steps(), runtime.steps());
    let mut expected = [0.0_f32; 32];
    assert_eq!(
        runtime.render_f32(0, 0.001, 1, &mut expected),
        expected.len()
    );
    let expected_state = snapshot_bits(&runtime);
    let expected_ledger = runtime.ledger_json();
    for _ in 0..2 {
        runtime.set_input_by_name("load", 70.0).unwrap();
        runtime.step(0.001).unwrap();
        assert!(runtime.step(f64::NAN).is_err());
        assert!(runtime.is_halted());
        runtime.restore(&saved).unwrap();
        assert!(!runtime.is_halted());
        assert!(runtime.take_refusal().is_none());
        assert_eq!(snapshot_bits(&runtime), initial);
        assert_eq!(runtime.time_s(), saved.time_s());
        assert_eq!(runtime.steps(), saved.steps());
        let mut actual = [0.0_f32; 32];
        assert_eq!(runtime.render_f32(0, 0.001, 1, &mut actual), actual.len());
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        assert_eq!(snapshot_bits(&runtime), expected_state);
        assert_eq!(runtime.ledger_json(), expected_ledger);
    }
}

#[test]
fn foreign_checkpoint_is_atomic_and_saved_refusals_remain_once_delivered() {
    let mut a = AssemblyRuntime::load(FORCED_FSIM, &[STEEL_PACK], None).unwrap();
    let mut b = AssemblyRuntime::load(FORCED_FSIM, &[STEEL_PACK], None).unwrap();
    a.step(0.001).unwrap();
    let foreign = a.checkpoint().unwrap();
    b.step(0.002).unwrap();
    let refusal = b.step(-0.01).unwrap_err();
    let halted = b.checkpoint().unwrap();
    assert!(halted.is_halted());
    let state = snapshot_bits(&b);
    let ledger = b.ledger_json();
    assert_eq!(
        b.restore(&foreign).unwrap_err().code,
        "checkpoint-restore-refused"
    );
    assert_eq!(b.time_s(), halted.time_s());
    assert_eq!(b.steps(), halted.steps());
    assert_eq!(snapshot_bits(&b), state);
    assert_eq!(b.ledger_json(), ledger);
    assert!(b.is_halted());
    assert_eq!(b.take_refusal(), Some(refusal.clone()));
    assert!(b.take_refusal().is_none());
    b.restore(&halted).unwrap();
    assert_eq!(b.take_refusal(), Some(refusal));
    assert!(b.take_refusal().is_none());
}

#[test]
fn checkpoint_rewinds_thermocouple_history_with_the_physics() {
    let source = INLINE_THERMAL_FSIM.replace(
        ":sample-rate 20Hz)\n)",
        ":sample-rate 20Hz :time-constant 0.2s)\n)",
    );
    assert!(source.contains(":time-constant 0.2s"));
    let mut runtime = AssemblyRuntime::load(source.as_bytes(), &[AL_PACK], None).unwrap();
    for _ in 0..4 {
        runtime.step(0.05).unwrap();
    }
    let saved = runtime.checkpoint().unwrap();
    let before = snapshot_bits(&runtime);
    let mut expected = Vec::new();
    for _ in 0..8 {
        runtime.step(0.05).unwrap();
        expected.push(snapshot_bits(&runtime));
    }
    assert_ne!(snapshot_bits(&runtime), before);
    runtime.restore(&saved).unwrap();
    assert_eq!(snapshot_bits(&runtime), before);
    for expected in expected {
        runtime.step(0.05).unwrap();
        assert_eq!(snapshot_bits(&runtime), expected);
    }
}

#[test]
fn checkpoint_rewinds_microphone_delay_and_decimator_history() {
    let mut runtime =
        AssemblyRuntime::load(DRUM_FSIM, &[MYLAR_PACK, HICKORY_PACK, N2_PACK], None).unwrap();
    let dt = 1.0 / 48_000.0;
    for _ in 0..100 {
        runtime.step(dt).unwrap();
    }
    let saved = runtime.checkpoint().unwrap();
    let before = snapshot_bits(&runtime);
    let mut expected = [0.0_f32; 48];
    assert_eq!(runtime.render_f32(0, dt, 1, &mut expected), expected.len());
    assert!(expected.iter().any(|&value| value != 0.0));
    let ledger = runtime.ledger_json();
    runtime.restore(&saved).unwrap();
    assert_eq!(snapshot_bits(&runtime), before);
    let mut actual = [0.0_f32; 48];
    assert_eq!(runtime.render_f32(0, dt, 1, &mut actual), actual.len());
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    assert_eq!(runtime.ledger_json(), ledger);
}

#[test]
fn checkpoint_replays_impacts_and_restores_event_limits() {
    let mut runtime = bouncing_runtime(0.2, -1.0, 10.0);
    runtime.set_event_config(hybrid_limits()).unwrap();
    let saved = runtime.checkpoint().unwrap();
    runtime.step(0.3).unwrap();
    let expected = snapshot_bits(&runtime);
    let ledger = runtime.ledger_json();
    runtime
        .set_event_config(fs_runtime::EventSetConfig {
            time_tolerance_s: 0.01,
            max_bisections: 1,
        })
        .unwrap();
    runtime.restore(&saved).unwrap();
    assert_eq!(runtime.event_config(), Some(hybrid_limits()));
    assert_eq!(runtime.time_s(), 0.0);
    assert_eq!(runtime.ledger().sink_heat_j(), 0.0);
    runtime.step(0.3).unwrap();
    assert_eq!(snapshot_bits(&runtime), expected);
    assert_eq!(runtime.ledger_json(), ledger);
}
