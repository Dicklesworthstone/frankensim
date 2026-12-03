//! Spatial effort controls retain the native owner and its energy accounting.

use super::*;
use fs_ports::PortKind;
use fs_qty::Dims;
use fs_runtime::LiveInputSpec;

fn extend(source: &[u8], declarations: &str) -> Vec<u8> {
    let source = std::str::from_utf8(source).unwrap();
    let end = source.rfind(')').unwrap();
    format!("{}\n{declarations}\n{}", &source[..end], &source[end..]).into_bytes()
}

const FILM_INPUTS: &str = r#"
  (source "push_a" :part "lower" :port "force_x" :history (constant 0.01N))
  (source "push_b" :part "upper" :port "force_x" :history (constant 0.02N))
  (source "spin" :part "lower" :port "torque_z" :history (constant 0.00001N*m))
  (probe "lower_vx" :kind field-quantity :target "lower"
    :quantity "velocity-x" :dims (1 0 -1 0 0 0) :sample-rate 100Hz)
  (probe "upper_vx" :kind field-quantity :target "upper"
    :quantity "velocity-x" :dims (1 0 -1 0 0 0) :sample-rate 100Hz)
"#;

fn probe(runtime: &AssemblyRuntime, name: &str) -> f64 {
    let mut values = vec![0.0; runtime.snapshot_len()];
    runtime.read_probes(&mut values).unwrap();
    let offset = runtime
        .probes()
        .probes
        .iter()
        .find(|p| p.name == name)
        .unwrap()
        .offset;
    values[offset]
}

fn snapshot(runtime: &AssemblyRuntime) -> Vec<u64> {
    let mut values = vec![0.0; runtime.snapshot_len()];
    runtime.read_probes(&mut values).unwrap();
    values.into_iter().map(f64::to_bits).collect()
}

#[test]
fn spatial_constant_inputs_preserve_native_viscous_and_relaxation_parity() {
    let film = extend(FILM_FSIM, FILM_INPUTS);
    let film = assert_registry_parity(
        "live spatial viscous loads",
        &film,
        &[SENS_PACK, PG50_PACK],
        None,
        0.01,
        2,
        &["push_a", "push_b", "spin"],
    );
    assert_eq!(film.inputs()[0].unit, "N");
    assert_eq!(film.inputs()[2].unit, "N*m");
    let rubber = extend(
        RUB298_FSIM,
        r#"
  (source "push" :part "moving_clamp" :port "force_x" :history (constant 0.01N))
  (source "spin" :part "moving_clamp" :port "torque_x" :history (constant 0.00001N*m))
  (probe "moving_spin" :kind field-quantity :target "moving_clamp"
    :quantity "angular-velocity-x" :dims (0 0 -1 0 0 0) :sample-rate 4Hz)
"#,
    );
    assert_registry_parity(
        "live spatial relaxation loads",
        &rubber,
        &[STEEL_PACK, SENS_PACK, RUBBER_PACK],
        None,
        0.01,
        2,
        &["push", "spin"],
    );
}

#[test]
fn changed_spatial_inputs_deliver_impulse_and_replay_through_checkpoints() {
    let source = extend(FILM_FSIM, FILM_INPUTS);
    let mut runtime = AssemblyRuntime::load(&source, &[SENS_PACK, PG50_PACK], None).unwrap();
    runtime.step(0.01).unwrap();
    let before = snapshot(&runtime);
    runtime.set_input_by_name("push_a", -0.04).unwrap();
    runtime.set_input_by_name("push_b", 0.01).unwrap();
    runtime.set_input_by_name("spin", -0.00002).unwrap();
    assert_eq!(
        snapshot(&runtime),
        before,
        "pending input cannot change accepted state"
    );
    assert_eq!(
        runtime
            .set_input_by_name("spin", f64::NAN)
            .unwrap_err()
            .code,
        "non-finite-input"
    );
    let saved = runtime.checkpoint().unwrap();
    runtime.step(0.02).unwrap();

    // Each aluminum disc has mass rho*pi*r^2*h and axial inertia m*r^2/2.
    // Film forces cancel in the pair's total linear momentum; no damping
    // coefficient appears in these external-impulse oracles.
    let mass = 2700.0 * std::f64::consts::PI * 0.05_f64.powi(2) * 0.01;
    let inertia = 0.5 * mass * 0.05_f64.powi(2);
    let momentum = mass * (probe(&runtime, "lower_vx") + probe(&runtime, "upper_vx"));
    let spin = inertia * (probe(&runtime, "lower_spin") + probe(&runtime, "upper_spin"));
    assert!((momentum - (0.03 * 0.01 - 0.03 * 0.02)).abs() < 1.0e-11);
    // The film's offset attachment arms let the pushes alone move the
    // counter-rotating discs' spin sum (about -4.7e-11 here; nothing without
    // the initial spins). So the torque's own impulse is the difference from a
    // control run with the same pushes and no torque.
    let mut control = AssemblyRuntime::load(&source, &[SENS_PACK, PG50_PACK], None).unwrap();
    control.set_input_by_name("spin", 0.0).unwrap();
    control.step(0.01).unwrap();
    control.set_input_by_name("push_a", -0.04).unwrap();
    control.set_input_by_name("push_b", 0.01).unwrap();
    control.step(0.02).unwrap();
    let pushed = inertia * (probe(&control, "lower_spin") + probe(&control, "upper_spin"));
    assert!((spin - pushed - (0.00001 * 0.01 - 0.00002 * 0.02)).abs() < 1.0e-11);
    assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-10);
    let expected = snapshot(&runtime);
    let ledger = runtime.ledger_json();
    runtime.set_input_by_name("push_a", 0.2).unwrap();
    runtime.set_input_by_name("spin", 0.00003).unwrap();
    runtime.step(0.01).unwrap();
    runtime.restore(&saved).unwrap();
    runtime.step(0.02).unwrap();
    assert_eq!(snapshot(&runtime), expected);
    assert_eq!(runtime.ledger_json(), ledger);
}

#[test]
fn explicit_spatial_input_declares_the_owners_force_port() {
    let source = extend(
        FILM_FSIM,
        r#"(probe "upper_vx" :kind field-quantity :target "upper"
          :quantity "velocity-x" :dims (1 0 -1 0 0 0) :sample-rate 100Hz)"#,
    );
    let catalog = PackCatalog::from_raw_bytes(&[SENS_PACK, PG50_PACK]).unwrap();
    let admitted = admit_assembly_source(&source, &catalog).unwrap();
    let target = admitted
        .draft
        .input()
        .parts
        .iter()
        .find(|p| p.name == "upper")
        .unwrap()
        .entity;
    let input = LiveInputSpec {
        name: "push".into(),
        target,
        target_name: "upper".into(),
        port: "force_x".into(),
        domain: PortKind::MechanicalForceVelocity,
        dims: Dims([1, 1, -2, 0, 0, 0]),
        default_value: 0.01,
    };
    let mut runtime = AssemblyRuntime::from_draft_inputs(
        &admitted.draft,
        &admitted.card_store,
        &[input.clone()],
        admitted.seed,
    )
    .unwrap();
    assert_eq!(runtime.inputs().len(), 1);
    runtime.set_input_by_name("push", 0.02).unwrap();
    runtime.step(0.01).unwrap();
    assert!(probe(&runtime, "upper_vx") > 0.0);
    let mut wrong_domain = input;
    wrong_domain.domain = PortKind::RotationalTorqueAngularVelocity;
    let refusal = AssemblyRuntime::from_draft_inputs(
        &admitted.draft,
        &admitted.card_store,
        &[wrong_domain],
        admitted.seed,
    )
    .err()
    .unwrap();
    assert_eq!(refusal.code, "invalid-input");
}

#[test]
fn spatial_inputs_refuse_wrong_units_and_non_spatial_owners() {
    let source = extend(FILM_FSIM, FILM_INPUTS);
    let wrong = std::str::from_utf8(&source)
        .unwrap()
        .replace("constant 0.01N)", "constant 0.01N*m)");
    let refusal = AssemblyRuntime::load(wrong.as_bytes(), &[SENS_PACK, PG50_PACK], None)
        .err()
        .unwrap();
    assert_eq!(refusal.code, "invalid-input");
    assert!(refusal.message.contains("push_a"));

    let wrong = std::str::from_utf8(FORCED_FSIM)
        .unwrap()
        .replace(":port \"mechanics\"", ":port \"force_x\"");
    assert!(wrong.contains(":port \"force_x\""));
    let refusal = AssemblyRuntime::load(wrong.as_bytes(), &[STEEL_PACK], None)
        .err()
        .unwrap();
    assert_eq!(refusal.code, "lowering-refused");
    assert!(refusal.message.contains("load"));
}
