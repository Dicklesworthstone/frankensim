//! Authored feedback scenes use real plant, controller and actuator Components.

use super::{element, example, run_binary, scene_context, value};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 2e-9 * (1.0 + expected.abs()),
        "{actual} != {expected}"
    );
}

fn probe(scene: &fs_cli::SystemScene, path: &str) -> f64 {
    scene.probe(path).unwrap().unwrap()
}

#[test]
fn affine_and_sampled_feedback_follow_independent_mass_recurrences_and_resume() {
    for (name, sampled) in [
        ("feedback_position.json", false),
        ("sampled_pi_velocity.json", true),
    ] {
        let path = example(name);
        let authored = std::fs::read_to_string(&path).unwrap();
        // A second physics step does not divide the controller's sample period.
        // The kernel must still sample once per period and hold between events.
        for split_samples in [false, true] {
            if split_samples && !sampled {
                continue;
            }
            let text = if split_samples {
                authored.replace("\"step_s\": 0.03125", "\"step_s\": 0.046875")
            } else {
                authored.clone()
            };
            let mut scene = fs_cli::SystemScene::from_text(&text, &path).unwrap();
            assert_eq!(scene.probe("controller.output0").unwrap(), None);
            assert_eq!(scene.probe("drive.command").unwrap(), None);
            let (mut position, mut velocity) = if sampled { (0.0, 0.0) } else { (0.25, -0.5) };
            let initial_energy = velocity * velocity; // m = 2 kg.
            let (mut integral, mut command, mut samples) = (0.0, 0.0, 0_u32);
            let mut saved = None;
            scene_context(|cx, _| {
                while !scene.is_finished() {
                    let start = scene.time_s();
                    let reference = if sampled {
                        1.0
                    } else if start < 0.5 {
                        1.0 - 3.0 * start
                    } else {
                        -0.5
                    };
                    if sampled {
                        if start >= f64::from(samples) * 0.125 {
                            let error = reference - velocity;
                            command = 2.0 * integral + 3.0 * error;
                            integral += 0.125 * error;
                            samples += 1;
                        }
                    } else {
                        command = 4.0 * (reference - position) - 3.0 * velocity;
                    }
                    assert!(scene.advance(f64::MAX, cx).unwrap());
                    let dt = scene.time_s() - start;
                    let next_velocity = velocity + dt * command / 2.0;
                    position += 0.5 * dt * (velocity + next_velocity);
                    velocity = next_velocity;
                    close(probe(&scene, "plant.position_m"), position);
                    close(probe(&scene, "plant.velocity_m_s"), velocity);
                    close(probe(&scene, "controller.output0"), command);
                    close(probe(&scene, "drive.command"), command);
                    close(probe(&scene, "reference.output0"), reference);
                    close(probe(&scene, "reference.time_s"), scene.time_s());
                    close(
                        probe(&scene, "drive.energy_in_j"),
                        initial_energy - velocity * velocity,
                    );
                    if sampled {
                        close(probe(&scene, "controller.x0"), integral);
                        assert_eq!(probe(&scene, "controller.sample_count"), f64::from(samples));
                        close(probe(&scene, "controller.time_s"), scene.time_s());
                    }
                    assert!(scene.ledger().energy_residual_j().abs() < 2e-9);
                    if saved.is_none() && scene.time_s() >= 0.5 {
                        saved = Some(scene.checkpoint().unwrap());
                    }
                }
                let (bytes, root) = saved.unwrap();
                let mut resumed = fs_cli::SystemScene::from_text(&text, &path).unwrap();
                resumed.resume_checkpoint(&bytes, root).unwrap();
                resumed.run(cx).unwrap();
                assert_eq!(resumed.render_json(), scene.render_json());
            });
            if sampled {
                assert_eq!(samples, 16);
            }
            if !split_samples {
                let (code, json, stderr) = run_binary(&["--json", "system", &path]);
                assert_eq!(code, 0, "{stderr}");
                assert_eq!(json, scene.render_json());
            }
        }
    }
}

#[test]
fn controlled_current_charges_with_the_declared_sign_and_point_sampled_commands() {
    let path = example("signal_current_charge.json");
    let authored = std::fs::read_to_string(&path).unwrap();
    for prescribed in [false, true] {
        let text = if prescribed {
            authored.replace(
                r#"{"signal": "reference.output", "to": ["drive.command"]}"#,
                r#"{"prescribe": "drive.command", "value": {"table": [[0, -2], [0.5, -1]]}}"#,
            )
        } else {
            authored.clone()
        };
        let mut scene = fs_cli::SystemScene::from_text(&text, &path).unwrap();
        let mut charge = 0.25;
        scene_context(|cx, _| {
            while !scene.is_finished() {
                let start = scene.time_s();
                let command = if prescribed { -2.0 + 2.0 * start } else { -2.0 };
                assert!(scene.advance(f64::MAX, cx).unwrap());
                charge -= command * (scene.time_s() - start);
                close(probe(&scene, "capacitor.charge_c"), charge);
                close(probe(&scene, "capacitor.voltage_v"), charge / 0.5);
                close(probe(&scene, "drive.command"), command);
                // Energy = q^2 / (2 C), with C = 0.5 F. Source work is signed
                // into the source, so charging the capacitor makes it negative.
                close(
                    probe(&scene, "drive.energy_in_j"),
                    0.25 * 0.25 - charge * charge,
                );
                assert!(scene.ledger().energy_residual_j().abs() < 2e-9);
            }
        });
        if !prescribed {
            let (code, json, stderr) = run_binary(&["--json", "system", &path]);
            assert_eq!(code, 0, "{stderr}");
            assert_eq!(json, scene.render_json());
            close(value(&json, &element("capacitor"), "charge_c"), 1.25);
            close(value(&json, &element("drive"), "energy_in_j"), -1.5);
        }
    }
}

#[test]
fn mapped_controller_outputs_drive_two_axes_with_independent_work_accounts() {
    let path = example("sampled_two_axis.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut scene = fs_cli::SystemScene::from_text(&text, &path).unwrap();
    let mut position = [0.2, -0.1];
    let mut velocity = [-0.25, 0.5];
    let mass = [2.0, 4.0];
    let initial_energy = [0.0625, 0.5];
    let mut integral = [0.1, -0.2];
    let mut output = [0.0; 2];
    let mut samples = 0_u32;
    let mut saved = None;
    scene_context(|cx, _| {
        while !scene.is_finished() {
            let start = scene.time_s();
            if start >= f64::from(samples) * 0.125 {
                let error = [1.0 - velocity[0], -0.5 - velocity[1]];
                // Independent sampled PI laws in controller coordinates,
                // followed by the authored two-axis actuator allocation.
                output = [
                    2.0 * integral[0] + 3.0 * error[0],
                    3.0 * integral[1] + 4.0 * error[1],
                ];
                for axis in 0..2 {
                    integral[axis] += 0.125 * error[axis];
                }
                samples += 1;
            }
            let forces = [output[0] + 0.5 * output[1], -0.25 * output[0] + output[1]];
            assert!(scene.advance(f64::MAX, cx).unwrap());
            let dt = scene.time_s() - start;
            for (axis, name) in ["x", "y"].into_iter().enumerate() {
                let next = velocity[axis] + dt * forces[axis] / mass[axis];
                position[axis] += 0.5 * dt * (velocity[axis] + next);
                velocity[axis] = next;
                close(
                    probe(&scene, &format!("plant_{name}.position_m")),
                    position[axis],
                );
                close(probe(&scene, &format!("plant_{name}.velocity_m_s")), next);
                close(
                    probe(&scene, &format!("drive_{name}.command")),
                    forces[axis],
                );
                close(
                    probe(&scene, &format!("drive_{name}.energy_in_j")),
                    initial_energy[axis] - 0.5 * mass[axis] * next * next,
                );
                close(
                    probe(&scene, &format!("controller.output{axis}")),
                    output[axis],
                );
                close(
                    probe(&scene, &format!("controller.x{axis}")),
                    integral[axis],
                );
            }
            assert_eq!(probe(&scene, "controller.sample_count"), f64::from(samples));
            assert!(scene.ledger().energy_residual_j().abs() < 2e-9);
            if saved.is_none() && scene.time_s() >= 0.5 {
                saved = Some(scene.checkpoint().unwrap());
            }
        }
        assert_eq!(samples, 16);
        let (bytes, root) = saved.unwrap();
        let mut resumed = fs_cli::SystemScene::from_text(&text, &path).unwrap();
        resumed.resume_checkpoint(&bytes, root).unwrap();
        resumed.run(cx).unwrap();
        assert_eq!(resumed.render_json(), scene.render_json());

        let changed_map = text.replace("[[1, 0.5]]", "[[1, 0.25]]");
        let mut changed = fs_cli::SystemScene::from_text(&changed_map, &path).unwrap();
        assert!(changed.resume_checkpoint(&bytes, root).is_err());
        assert_eq!(changed.time_s(), 0.0);
    });
    let (code, json, stderr) = run_binary(&["--json", "system", &path]);
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(json, scene.render_json());
}

#[test]
fn signal_projection_admission_preserves_copy_connections_and_rejects_invalid_maps() {
    let path = example("sampled_pi_velocity.json");
    let original = std::fs::read_to_string(&path).unwrap();
    let projected = original.replace(
        r#"{"signal": "controller.output", "to": ["drive.command"]}"#,
        r#"{"signal": "controller.output", "to": ["drive.command"], "matrix": [[1]]}"#,
    );
    assert_ne!(projected, original);
    let mut copied = fs_cli::SystemScene::from_text(&original, &path).unwrap();
    let mut mapped = fs_cli::SystemScene::from_text(&projected, &path).unwrap();
    scene_context(|cx, _| {
        copied.run(cx).unwrap();
        mapped.run(cx).unwrap();
    });
    assert_eq!(mapped.render_json(), copied.render_json());

    let text = std::fs::read_to_string(example("sampled_two_axis.json")).unwrap();
    for (changed, expected) in [
        (
            text.replace("[[1, 0.5]]", "[[1, 0.5], [0, 1]]"),
            "row count",
        ),
        (text.replace("[[1, 0.5]]", "[[1]]"), "column count"),
        (text.replace("[[1, 0.5]]", "[[1, null]]"), "finite number"),
        (
            text.replace("\"drive_x.command\"", "\"plant_x.p\""),
            "signal input",
        ),
    ] {
        let error = fs_cli::SystemScene::from_text(&changed, "invalid-signal-map.json")
            .err()
            .unwrap();
        assert!(
            error.message.contains(expected),
            "expected {expected}: {error}"
        );
    }
    // Vector-to-scalar wiring must remain explicit, and the same command
    // input may never have two writers even when both use the same map.
    for changed in [
        text.replace(", \"matrix\": [[1, 0.5]]", ""),
        text.replace(
            "[\"drive_x.command\"]",
            "[\"drive_x.command\", \"drive_x.command\"]",
        ),
    ] {
        assert!(fs_cli::SystemScene::from_text(&changed, "invalid-signal-wiring.json").is_err());
    }
}

fn adaptive(text: &str, order: u32, source_work: bool) -> String {
    let work = if source_work {
        r#", "drive.energy_in_j": {"absolute": 0.001, "relative": 0}"#
    } else {
        ""
    };
    text.replacen(
        "\"elements\":",
        &format!(
            r#""adaptive": {{"order": {order}, "tolerances": {{
          "plant.position_m": {{"absolute": 0.001, "relative": 0}},
          "plant.velocity_m_s": {{"absolute": 0.001, "relative": 0}}{work}
        }}}}, "elements":"#
        ),
        1,
    )
}

#[test]
fn control_scene_validation_preserves_shapes_observation_opt_in_and_error_accounts() {
    let affine = std::fs::read_to_string(example("feedback_position.json")).unwrap();
    let sampled = std::fs::read_to_string(example("sampled_pi_velocity.json")).unwrap();
    for (text, expected) in [
        (
            affine.replace("\"publish\": true", "\"publish\": false"),
            "plant.position",
        ),
        (
            affine.replace("\"publish\": true", "\"publish\": 1"),
            "publish",
        ),
        (
            affine.replace(
                "\"publish\": true",
                "\"publish\": true, \"publish_state\": false",
            ),
            "publish",
        ),
        (
            affine.replace("[[4, -4, -3]]", "[[4, -4, -3], [1, 2]]"),
            "column count",
        ),
        (
            affine.replace("\"bias\": [0]", "\"bias\": [0, 1]"),
            "expected 1 coefficients",
        ),
        (affine.replace("\"translation\"", "\"thermal\""), "domain"),
        (
            sampled.replace("\"waveforms\": [1]", "\"waveforms\": []"),
            "waveforms",
        ),
        (
            sampled.replace("\"sample_period_s\": 0.125", "\"sample_period_s\": 0"),
            "sample_period_s",
        ),
        (
            sampled.replace("\"c\": [[2]]", "\"c\": [[2, 3]]"),
            "column count",
        ),
        (adaptive(&affine, 1, false), "drive.energy_in_j"),
        (adaptive(&affine, 2, true), "supported order is 1"),
        (adaptive(&sampled, 1, true), "fixed step_s"),
    ] {
        let error = fs_cli::SystemScene::from_text(&text, "control-invalid.json")
            .err()
            .unwrap();
        assert!(
            error.message.contains(expected),
            "expected {expected:?}: {error}"
        );
    }
    let mut scene =
        fs_cli::SystemScene::from_text(&adaptive(&affine, 1, true), "adaptive-control.json")
            .unwrap();
    scene_context(|cx, _| scene.run(cx).unwrap());
    let velocity = probe(&scene, "plant.velocity_m_s");
    close(
        probe(&scene, "drive.energy_in_j"),
        0.25 - velocity * velocity,
    );
    assert!(scene.ledger().energy_residual_j().abs() < 2e-9);

    // A generic point command needs the first-order guard even without an
    // affine map, SignalSource or published plant measurement in the graph.
    // SI-named mean commands keep their separate higher-order coverage in
    // the parent module's controlled-source tests.
    let direct = r#"{
      "schema": "frankensim.system.v0", "duration_s": 0.25, "step_s": 0.125,
      "elements": {
        "plant": {"kind": "mass", "mass_kg": 2},
        "drive": {"kind": "controlled_effort", "domain": "translation"}
      },
      "connections": [
        {"join": ["plant.p", "drive.p"]},
        {"prescribe": "drive.command", "value": -2}
      ]
    }"#;
    let error =
        fs_cli::SystemScene::from_text(&adaptive(direct, 2, true), "point-command-order.json")
            .err()
            .unwrap();
    assert!(error.message.contains("supported order is 1"), "{error}");
    let mut direct_scene =
        fs_cli::SystemScene::from_text(&adaptive(direct, 1, true), "point-command.json").unwrap();
    scene_context(|cx, _| direct_scene.run(cx).unwrap());
    close(probe(&direct_scene, "plant.velocity_m_s"), -0.25);
    close(probe(&direct_scene, "drive.energy_in_j"), -0.0625);

    // Existing accepted-state observations can also command an actuator;
    // requiring order one cannot depend on using a new signal element.
    let thermal_feedback = r#"{
      "schema": "frankensim.system.v0", "duration_s": 0.25, "step_s": 0.125,
      "adaptive": {"order": 2, "tolerances": {
        "plant.position_m": {"absolute": 0.001, "relative": 0},
        "plant.velocity_m_s": {"absolute": 0.001, "relative": 0},
        "sensor.temperature_k": {"absolute": 0.001, "relative": 0},
        "drive.energy_in_j": {"absolute": 0.001, "relative": 0}
      }},
      "elements": {
        "plant": {"kind": "mass", "mass_kg": 2},
        "sensor": {"kind": "heat_capacity", "capacity_j_k": 1, "temperature_k": 300},
        "drive": {"kind": "controlled_effort", "domain": "translation"}
      },
      "connections": [
        {"join": ["plant.p", "drive.p"]},
        {"prescribe": "sensor.heat", "heat_rate_w": 1},
        {"signal": "sensor.temperature", "to": ["drive.command"]}
      ]
    }"#;
    let error = fs_cli::SystemScene::from_text(thermal_feedback, "signal-feedback-order.json")
        .err()
        .unwrap();
    assert!(error.message.contains("supported order is 1"), "{error}");
}

#[test]
fn controlled_hydraulics_close_volume_work_and_heat_and_resume() {
    let path = example("controlled_hydraulics.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut scene = fs_cli::SystemScene::from_text(&text, &path).unwrap();
    assert_eq!(scene.probe("pump.flow_m3_s").unwrap(), None);
    assert_eq!(scene.probe("reservoir.pressure_pa").unwrap(), None);
    let (capacity, resistance, initial_volume) = (1e-9, 1e9, 2e-4);
    let mut volume = initial_volume;
    let (mut pump_work, mut reservoir_work, mut heat) = (0.0, 0.0, 0.0);
    let mut flow_signs = [false; 2];
    let mut events = [false; 3];
    let mut saved = None;
    scene_context(|cx, _| {
        while !scene.is_finished() {
            let start = scene.time_s();
            let command = if start < 0.6 {
                -1e-4
            } else if start < 1.2 {
                1e-4
            } else {
                -2e-4
            };
            let reservoir_pressure = if start < 0.9 { 1e5 } else { 5e4 };
            assert!(scene.advance(f64::MAX, cx).unwrap());
            let dt = scene.time_s() - start;
            // C dp/dt = -q_pump - (p - p_reservoir) / R.
            // Integrate the linear balance independently at the midpoint.
            let alpha = dt / (2.0 * resistance * capacity);
            let next_volume = ((1.0 - alpha) * volume
                + dt * (reservoir_pressure / resistance - command))
                / (1.0 + alpha);
            let pressure = (volume + next_volume) / (2.0 * capacity);
            let flow = (pressure - reservoir_pressure) / resistance;
            let pump_increment = dt * pressure * command;
            pump_work += pump_increment;
            reservoir_work += dt * reservoir_pressure * flow;
            heat += dt * resistance * flow * flow;
            volume = next_volume;
            flow_signs[if command > 0.0 { 1 } else { 0 }] = true;
            assert!(pump_increment * command > 0.0);
            close(probe(&scene, "store.volume_m3"), volume);
            close(probe(&scene, "store.pressure_pa"), volume / capacity);
            close(probe(&scene, "pump.flow_m3_s"), command);
            close(probe(&scene, "pump.command"), command);
            close(probe(&scene, "reservoir.pressure_pa"), reservoir_pressure);
            close(probe(&scene, "line.flow_m3_s"), flow);
            close(probe(&scene, "line.heat_w"), resistance * flow * flow);
            close(probe(&scene, "pump.energy_in_j"), pump_work);
            close(probe(&scene, "reservoir.energy_in_j"), reservoir_work);
            close(probe(&scene, "oil.temperature_k"), 300.0 + heat / 50.0);
            close(
                (volume * volume - initial_volume * initial_volume) / (2.0 * capacity)
                    + pump_work
                    + reservoir_work
                    + heat,
                0.0,
            );
            assert!(scene.ledger().energy_residual_j().abs() < 2e-8);
            for (seen, event) in events.iter_mut().zip([0.6, 0.9, 1.2]) {
                assert!(!(start < event && scene.time_s() > event + 1e-12));
                *seen |= (scene.time_s() - event).abs() < 1e-12;
            }
            if saved.is_none() && scene.time_s() >= 0.9 {
                saved = Some(scene.checkpoint().unwrap());
            }
        }
        let (bytes, root) = saved.unwrap();
        let mut resumed = fs_cli::SystemScene::from_text(&text, &path).unwrap();
        resumed.resume_checkpoint(&bytes, root).unwrap();
        resumed.run(cx).unwrap();
        assert_eq!(resumed.render_json(), scene.render_json());
        let mut changed =
            fs_cli::SystemScene::from_text(&text.replace("[0.9, 5e4]", "[0.9, 6e4]"), &path)
                .unwrap();
        assert!(changed.resume_checkpoint(&bytes, root).is_err());
        assert_eq!(changed.time_s(), 0.0);
    });
    assert!(flow_signs.into_iter().all(|seen| seen));
    assert!(events.into_iter().all(|seen| seen));
    let (code, json, stderr) = run_binary(&["--json", "system", &path]);
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(json, scene.render_json());
}

const HYDRAULIC_LAWS: &str = r#"{
  "schema": "frankensim.system.v0", "duration_s": 0.25, "step_s": 0.25,
  "elements": {
    "gyrator": {"kind": "gyrator", "ratio": 3, "a": "hydraulic", "b": "rotation"},
    "transformer": {"kind": "modulated_transformer", "a": "rotation", "b": "hydraulic"},
    "loss": {"kind": "resistance_matrix", "domain": "hydraulic", "matrix": [[3, 1], [1, 2]]},
    "storage": {"kind": "port_hamiltonian",
      "energy": [[4]], "structure": [[0]], "dissipation": [[0]], "input": [[1]],
      "state": [0.125], "ports": [{"name": "p", "domain": "hydraulic", "role": "flow_in"}]},
    "case": {"kind": "heat_capacity", "capacity_j_k": 10, "temperature_k": 300}
  },
  "connections": [
    {"prescribe": "gyrator.a", "flow_m3_s": 2},
    {"prescribe": "gyrator.b", "angular_velocity_rad_s": 4},
    {"prescribe": "transformer.a", "angular_velocity_rad_s": 2},
    {"prescribe": "transformer.b", "pressure_pa": 5},
    {"prescribe": "transformer.ratio", "ratio": -3},
    {"prescribe": "loss.u", "flow_m3_s": [2, -1]},
    {"prescribe": "storage.p", "flow_m3_s": -0.5},
    {"join": ["case.heat", "loss.heat", "storage.heat"]}
  ]
}"#;

#[test]
fn hydraulic_converter_matrix_and_phs_ports_keep_native_power_equations() {
    let mut scene =
        fs_cli::SystemScene::from_text(HYDRAULIC_LAWS, "hydraulic-laws.json").unwrap();
    scene_context(|cx, _| scene.run(cx).unwrap());
    // Prescribed attachment flows enter these generic ports with the
    // opposite sign, just as in the other admitted power domains.
    let a = probe(&scene, "gyrator.effort_a");
    let b = probe(&scene, "gyrator.effort_b");
    close(a, -12.0); // e_a = 3 f_b, f_b = -4 rad/s.
    close(b, 6.0); // e_b = -3 f_a, f_a = -2 m^3/s.
    close(-2.0 * a - 4.0 * b, 0.0);
    let effort = probe(&scene, "transformer.effort_a");
    let flow = probe(&scene, "transformer.flow_b");
    close(effort, -15.0);
    close(flow, -6.0);
    close(-2.0 * effort + 5.0 * flow, 0.0);
    // R [-2, 1]' = [-5, 0]'; u' R u = 10 W, all delivered as heat.
    close(probe(&scene, "loss.u0.pressure_pa"), -5.0);
    close(probe(&scene, "loss.u1.pressure_pa"), 0.0);
    close(probe(&scene, "loss.heat_w"), 10.0);
    close(probe(&scene, "case.temperature_k"), 300.25);
    // dx/dt = 0.5 m^3/s, H = 2 x^2 J: final x = 0.25 m^3.
    close(probe(&scene, "storage.x0"), 0.25);
    close(probe(&scene, "storage.p.pressure_pa"), 0.75);
    close(probe(&scene, "storage.heat_w"), 0.0);
    close(
        value(&scene.render_json(), &element("storage"), "stored_change_j"),
        0.09375,
    );
    assert!(scene.ledger().energy_residual_j().abs() < 2e-9);
}

#[test]
fn hydraulic_scene_commands_and_domains_refuse_wrong_units_and_unknown_names() {
    let text = std::fs::read_to_string(example("controlled_hydraulics.json")).unwrap();
    for (from, to, expected) in [
        (
            r#""flow_m3_s": {"held_table""#,
            r#""current_a": {"held_table""#,
            "flow_m3_s",
        ),
        (
            r#""pressure_pa": {"held_table""#,
            r#""force_n": {"held_table""#,
            "pressure_pa",
        ),
        (
            r#""domain": "hydraulic""#,
            r#""domain": "steam""#,
            "electrical, hydraulic",
        ),
    ] {
        let changed = text.replace(from, to);
        assert_ne!(changed, text);
        let error = fs_cli::SystemScene::from_text(&changed, "invalid-hydraulic-command.json")
            .err()
            .unwrap();
        assert!(error.message.contains(expected), "{error}");
    }
    // Every shared Domain::parse consumer lists the newly admitted domain
    // while continuing to reject thermal/unknown power-domain declarations.
    for (from, to) in [
        (r#""a": "hydraulic""#, r#""a": "thermal""#),
        (r#""b": "hydraulic""#, r#""b": "thermal""#),
        (
            r#""domain": "hydraulic", "matrix""#,
            r#""domain": "thermal", "matrix""#,
        ),
        (
            r#""domain": "hydraulic", "role""#,
            r#""domain": "thermal", "role""#,
        ),
    ] {
        let changed = HYDRAULIC_LAWS.replace(from, to);
        assert_ne!(changed, HYDRAULIC_LAWS);
        let error = fs_cli::SystemScene::from_text(&changed, "invalid-hydraulic-domain.json")
            .err()
            .unwrap();
        assert!(error.message.contains("electrical, hydraulic"), "{error}");
    }
}

const SIGNAL_LIMITS: &str = r#"{
  "schema": "frankensim.system.v0", "duration_s": 1, "step_s": 0.19,
  "sample_every_s": 1,
  "elements": {
    "reference": {"kind": "signal_source", "waveforms": [
      {"held_table": [[0, -1], [0.25, 0.5], [0.5, 2], [0.75, 0]]},
      {"table": [[0, -4], [1, 4]]}, 9
    ]},
    "limits": {"kind": "signal_limiter", "lower": [0, -2, 3], "upper": [1, 2, 3]}
  },
  "connections": [{"signal": "reference.output", "to": ["limits.input"]}]
}"#;

#[test]
fn signal_limiter_scenes_bound_vector_inputs_and_replay_prescribed_events() {
    for prescribed in [false, true] {
        let text = if prescribed {
            SIGNAL_LIMITS.replace(
                r#"{"signal": "reference.output", "to": ["limits.input"]}"#,
                r#"{"prescribe": "limits.input", "value": [
                    {"held_table": [[0, -1], [0.25, 0.5], [0.5, 2], [0.75, 0]]},
                    {"table": [[0, -4], [1, 4]]}, 9
                ]}"#,
            )
        } else {
            SIGNAL_LIMITS.to_owned()
        };
        let path = "signal-limits.json";
        let mut scene = fs_cli::SystemScene::from_text(&text, path).unwrap();
        for index in 0..3 {
            assert_eq!(scene.probe(&format!("limits.output{index}")).unwrap(), None);
        }
        let mut events = [false; 3];
        let mut saved = None;
        scene_context(|cx, _| {
            while !scene.is_finished() {
                let start = scene.time_s();
                let first = if start < 0.25 || start >= 0.75 {
                    0.0
                } else if start < 0.5 {
                    0.5
                } else {
                    1.0
                };
                // A varying prescribed signal is sampled at the left end,
                // exactly as a connected SignalSource is; it is not averaged.
                let second = (-4.0 + 8.0 * start).clamp(-2.0, 2.0);
                assert!(scene.advance(f64::MAX, cx).unwrap());
                close(probe(&scene, "limits.output0"), first);
                close(probe(&scene, "limits.output1"), second);
                close(probe(&scene, "limits.output2"), 3.0);
                for (seen, event) in events.iter_mut().zip([0.25, 0.5, 0.75]) {
                    assert!(!(start < event && scene.time_s() > event + 1e-13));
                    *seen |= (scene.time_s() - event).abs() < 1e-13;
                }
                if saved.is_none() && scene.time_s() >= 0.5 {
                    saved = Some(scene.checkpoint().unwrap());
                }
            }
            let (bytes, root) = saved.unwrap();
            let mut resumed = fs_cli::SystemScene::from_text(&text, path).unwrap();
            resumed.resume_checkpoint(&bytes, root).unwrap();
            resumed.run(cx).unwrap();
            assert_eq!(resumed.render_json(), scene.render_json());
            assert_eq!(resumed.checkpoint().unwrap(), scene.checkpoint().unwrap());
            for (from, to) in [
                (r#""lower": [0, -2, 3]"#, r#""lower": [0.1, -2, 3]"#),
                (r#""upper": [1, 2, 3]"#, r#""upper": [0.9, 2, 3]"#),
            ] {
                let changed_text = text.replace(from, to);
                assert_ne!(changed_text, text);
                let mut changed = fs_cli::SystemScene::from_text(&changed_text, path).unwrap();
                let before = changed.render_json();
                assert!(changed.resume_checkpoint(&bytes, root).is_err());
                assert_eq!(changed.time_s(), 0.0);
                assert_eq!(changed.render_json(), before);
            }
        });
        assert!(events.into_iter().all(|seen| seen), "{events:?}");
        assert_eq!(scene.ledger().energy_residual_j(), 0.0);
    }
}

#[test]
fn signal_limiter_scene_admission_rejects_bad_bounds_and_input_shapes() {
    for (from, to, expected) in [
        (r#""lower": [0, -2, 3]"#, r#""lower": []"#, "lower"),
        (r#""upper": [1, 2, 3]"#, r#""upper": [1, 2]"#, "upper"),
        (
            r#""lower": [0, -2, 3]"#,
            r#""lower": [2, -2, 3]"#,
            "lower bound",
        ),
        (
            r#""upper": [1, 2, 3]"#,
            r#""upper": [1, 2, 1e400]"#,
            "finite",
        ),
        (
            r#"{"signal": "reference.output", "to": ["limits.input"]}"#,
            r#"{"prescribe": "limits.input", "value": [0, 1]}"#,
            "3 waveforms",
        ),
        (
            r#"{"signal": "reference.output", "to": ["limits.input"]}"#,
            r#"{"prescribe": "limits.input", "temperature_k": [300, 300, 300]}"#,
            "value",
        ),
    ] {
        let text = SIGNAL_LIMITS.replace(from, to);
        assert_ne!(text, SIGNAL_LIMITS);
        let error = fs_cli::SystemScene::from_text(&text, "invalid-signal-limits.json")
            .err()
            .unwrap();
        assert!(
            error.message.contains(expected),
            "expected {expected}: {error}"
        );
    }
}

/// `predictive_controller`: fs-control's receding-horizon planner pushing a
/// 2 kg mass with a held force, against the discrete Riccati regulator
/// computed here and against plans of two other solvers.
mod predictive {
    use super::{adaptive, close, element, example, probe, run_binary, scene_context, value};

    const MASS: f64 = 2.0;
    const PERIOD: f64 = 0.0625;
    const Q: [f64; 2] = [4.0, 1.0];
    const R: f64 = 0.1;
    const EXAMPLE: &str = "predictive_speed_limit.json";
    /// The example's limits: a force of 1 N and a speed of 0.3 m/s.
    const LIMITS: &str = r#", "input_limits": [[-1, 1]],
      "state_limits": [{"weights": [0, 1], "lower": -0.3, "upper": 0.3}]"#;

    /// The mass at `start` (position, velocity), measured whole, planned for
    /// with `limits` and pushed by a held force; `b` is `1 / MASS`.
    fn scene(start: [f64; 2], target: f64, limits: &str, duration: f64) -> String {
        format!(
            r#"{{
  "schema": "frankensim.system.v0",
  "duration_s": {duration},
  "step_s": 0.03125,
  "sample_every_s": 0.5,
  "elements": {{
    "plant": {{"kind": "mass", "mass_kg": {MASS}, "position_m": {}, "velocity_m_s": {},
      "publish": true}},
    "measure": {{"kind": "affine_signal", "matrix": [[1, 0], [0, 1]], "bias": [0, 0]}},
    "controller": {{
      "kind": "predictive_controller", "sample_period_s": {PERIOD},
      "a": [[0, 1], [0, 0]], "b": [[0], [0.5]],
      "state_cost": [[{}, 0], [0, {}]], "input_cost": [[{R}]], "horizon": 16{limits}
    }},
    "drive": {{"kind": "controlled_effort", "domain": "translation"}}
  }},
  "connections": [
    {{"signal": "plant.position", "to": ["measure.input0"]}},
    {{"signal": "plant.velocity", "to": ["measure.input1"]}},
    {{"signal": "measure.output", "to": ["controller.state"]}},
    {{"prescribe": "controller.state_ref", "value": [{target}, 0]}},
    {{"prescribe": "controller.input_ref", "value": 0}},
    {{"signal": "controller.control", "to": ["drive.command"]}},
    {{"join": ["plant.p", "drive.p"]}}
  ]
}}"#,
            start[0], start[1], Q[0], Q[1]
        )
    }

    /// The mass after `dt` under a held force `u`: exact for a constant force.
    fn held(x: [f64; 2], u: f64, dt: f64) -> [f64; 2] {
        let velocity = x[1] + dt * u / MASS;
        [x[0] + 0.5 * dt * (x[1] + velocity), velocity]
    }

    /// The gain `K` of `u = -K x` that minimizes the sum of `x'Qx + R u^2` for
    /// the mass held over each sample, `x' = A x + B u` with `A = [[1, T], [0,
    /// 1]]` and `B = [T^2 / 2m, T / m]`: the Riccati recursion from `P = 0`
    /// converges to the discrete algebraic Riccati solution. (SciPy's
    /// `solve_discrete_are` gives `K = [5.764101616345925, 5.600234220662031]`.)
    fn regulator() -> [f64; 2] {
        let b = [PERIOD * PERIOD / (2.0 * MASS), PERIOD / MASS];
        // A'v for a column v, and P v.
        let at = |v: [f64; 2]| [v[0], PERIOD * v[0] + v[1]];
        let times = |p: [[f64; 2]; 2], v: [f64; 2]| {
            [
                p[0][0] * v[0] + p[0][1] * v[1],
                p[1][0] * v[0] + p[1][1] * v[1],
            ]
        };
        // A'PB and B'PB.
        let products = |p: [[f64; 2]; 2]| {
            let pb = times(p, b);
            (at(pb), b[0] * pb[0] + b[1] * pb[1])
        };
        let mut p = [[0.0; 2]; 2];
        for _ in 0..1_000_000 {
            // A'PA column by column: A's columns are [1, 0] and [T, 1].
            let first = at(times(p, [1.0, 0.0]));
            let second = at(times(p, [PERIOD, 1.0]));
            let (apb, bpb) = products(p);
            let gain = R + bpb;
            let next = [
                [
                    Q[0] + first[0] - apb[0] * apb[0] / gain,
                    second[0] - apb[0] * apb[1] / gain,
                ],
                [
                    first[1] - apb[1] * apb[0] / gain,
                    Q[1] + second[1] - apb[1] * apb[1] / gain,
                ],
            ];
            let change = (0..4)
                .map(|index| (next[index / 2][index % 2] - p[index / 2][index % 2]).abs())
                .fold(0.0, f64::max);
            p = next;
            if change <= 1e-15 * p[0][0] {
                break;
            }
        }
        let (apb, bpb) = products(p);
        [apb[0] / (R + bpb), apb[1] / (R + bpb)]
    }

    /// With no limit, the plan's first move at each sample is the regulator's,
    /// `-K x`, the mass follows the regulator's recurrence, and the planner
    /// iterates not at all.
    #[test]
    fn without_a_limit_the_plan_moves_as_the_riccati_regulator() {
        let k = regulator();
        let text = scene([1.0, 0.0], 0.0, "", 2.0);
        let mut scene = fs_cli::SystemScene::from_text(&text, &example(EXAMPLE)).unwrap();
        let (mut x, mut u, mut samples) = ([1.0, 0.0], 0.0, 0_u32);
        scene_context(|cx, _| {
            while !scene.is_finished() {
                let start = scene.time_s();
                if start >= f64::from(samples) * PERIOD {
                    u = -(k[0] * x[0] + k[1] * x[1]);
                    samples += 1;
                }
                assert!(scene.advance(f64::MAX, cx).unwrap());
                x = held(x, u, scene.time_s() - start);
                close(probe(&scene, "plant.position_m"), x[0]);
                close(probe(&scene, "plant.velocity_m_s"), x[1]);
                close(probe(&scene, "controller.control0"), u);
                close(probe(&scene, "drive.command"), u);
                assert_eq!(probe(&scene, "controller.samples"), f64::from(samples));
                assert_eq!(probe(&scene, "controller.limited_samples"), 0.0);
                assert_eq!(probe(&scene, "controller.max_qp_iterations"), 0.0);
            }
        });
        assert_eq!(samples, 32);
    }

    /// From 1 m at rest the regulator alone passes 0.7 m/s. Held to 1 N and
    /// 0.3 m/s, the planner runs the mass at 0.3 m/s and never faster, and the
    /// mass ends where plans by two other solvers put it.
    #[test]
    fn a_speed_limit_in_the_plan_holds_the_mass_under_it_where_the_regulator_would_not() {
        let k = regulator();
        let (mut x, mut fastest) = ([1.0, 0.0], 0.0_f64);
        for _ in 0..96 {
            x = held(x, -(k[0] * x[0] + k[1] * x[1]), PERIOD);
            fastest = fastest.max(x[1].abs());
        }
        assert!(fastest > 0.7, "the regulator alone peaks at {fastest} m/s");

        let text = scene([1.0, 0.0], 0.0, LIMITS, 6.0);
        let mut scene = fs_cli::SystemScene::from_text(&text, &example(EXAMPLE)).unwrap();
        let (mut fastest, mut hardest) = (0.0_f64, 0.0_f64);
        scene_context(|cx, _| {
            while !scene.is_finished() {
                assert!(scene.advance(f64::MAX, cx).unwrap());
                fastest = fastest.max(probe(&scene, "plant.velocity_m_s").abs());
                hardest = hardest.max(probe(&scene, "controller.control0").abs());
            }
        });
        let (position, velocity) = (
            probe(&scene, "plant.position_m"),
            probe(&scene, "plant.velocity_m_s"),
        );
        eprintln!(
            "planned: fastest {fastest} m/s, hardest {hardest} N, at 6 s {position} m and \
             {velocity} m/s, a limit in {} of {} samples, at most {} QP iterations",
            probe(&scene, "controller.limited_samples"),
            probe(&scene, "controller.samples"),
            probe(&scene, "controller.max_qp_iterations"),
        );
        assert!(fastest <= 0.3 + 1e-7 && fastest > 0.3 - 1e-5, "{fastest}");
        assert!(hardest <= 1.0 + 1e-9, "{hardest}");
        assert!(probe(&scene, "controller.limited_samples") > 0.0);
        assert_eq!(probe(&scene, "controller.infeasible_samples"), 0.0);
        assert!(
            probe(&scene, "controller.max_qp_iterations")
                <= probe(&scene, "controller.qp_iteration_budget")
        );
        // SciPy's SLSQP and trust-constr, solving each sample's plan of 16
        // moves with the regulator's cost at its end, leave the mass at
        // (-0.0021568912, 0.0025166366) and (-0.0021568780, 0.0025166277).
        assert!((position + 0.002_156_88).abs() < 1e-5, "{position}");
        assert!((velocity - 0.002_516_63).abs() < 1e-5, "{velocity}");
    }

    /// The example is run into a ledger and explained, its target is moved,
    /// and it is run again: the mass comes to rest at each target.
    #[test]
    fn the_predictive_example_is_run_explained_changed_and_run_again() {
        let text = std::fs::read_to_string(example(EXAMPLE)).unwrap();
        let moved = text.replace(
            r#""prescribe": "controller.state_ref", "value": [0, 0]"#,
            r#""prescribe": "controller.state_ref", "value": [0.5, 0]"#,
        );
        assert_ne!(moved, text);
        let end = |name: &str, text: &str| {
            let scene = crate::scratch(name, text);
            let ledger = scene.with_file_name("planned.db");
            let ledger = ledger.to_str().unwrap();
            let (code, out, stderr) = run_binary(&["run", scene.to_str().unwrap(), ledger]);
            assert_eq!(code, 0, "{stderr}");
            let id = out
                .lines()
                .chain(stderr.lines())
                .find_map(|line| {
                    line.strip_prefix("run=")
                        .or_else(|| line.strip_prefix("ledger_run_id="))
                })
                .unwrap_or_else(|| panic!("no run is named in {out}{stderr}"));
            let (code, explained, stderr) = run_binary(&["explain", id, ledger]);
            assert_eq!(code, 0, "{stderr}");
            assert!(
                explained.contains("plans on the linear model"),
                "{explained}"
            );
            let (code, json, stderr) = run_binary(&["--json", "system", scene.to_str().unwrap()]);
            assert_eq!(code, 0, "{stderr}");
            value(&json, &element("plant"), "position_m")
        };
        let (home, half) = (end("given.json", &text), end("moved.json", &moved));
        eprintln!("at rest at {home} m, and at {half} m with the target at 0.5 m");
        // SLSQP and trust-constr: -0.0021568912 and -0.0021568780; 0.4999513546
        // and 0.4999513455.
        assert!((home + 0.002_156_88).abs() < 1e-5, "{home}");
        assert!((half - 0.499_951_35).abs() < 1e-5, "{half}");

        let (code, words, stderr) = run_binary(&["system", &example(EXAMPLE)]);
        assert_eq!(code, 0, "{stderr}");
        let from = words
            .find("Predictive controller controller:")
            .expect("a paragraph");
        eprintln!("{}", &words[from..]);
        assert!(words[from..].contains("a limit shaped the plan"), "{words}");
        assert!(
            !words[from..].contains("no plan kept every limit"),
            "{words}"
        );
    }

    /// Started at 0.6 m/s with 0.3 m/s allowed and 1 N to brake, no plan keeps
    /// the limit for the first samples: the run reports them, or stops at the
    /// first when `refuse_infeasible` is set.
    #[test]
    fn samples_without_a_plan_that_keeps_every_limit_are_reported_or_refused() {
        let text = scene([0.0, 0.6], 0.0, LIMITS, 2.0);
        let mut scene = fs_cli::SystemScene::from_text(&text, &example(EXAMPLE)).unwrap();
        scene_context(|cx, _| scene.run(cx).unwrap());
        let infeasible = probe(&scene, "controller.infeasible_samples");
        let violation = probe(&scene, "controller.max_violation");
        eprintln!("{infeasible} samples with no plan; the largest planned violation {violation}");
        assert!(infeasible > 0.0, "{infeasible}");
        assert!(violation > 0.0, "{violation}");
        let words = scene.render_text();
        assert!(words.contains("no plan kept every limit"), "{words}");

        let refusing = text.replace(
            r#""horizon": 16"#,
            r#""horizon": 16, "refuse_infeasible": true"#,
        );
        assert_ne!(refusing, text);
        let path = crate::scratch("refusing.json", &refusing);
        let (code, out, stderr) = run_binary(&["system", path.to_str().unwrap()]);
        assert_ne!(code, 0, "{out}");
        assert!(stderr.contains("infeasible"), "{stderr}");
    }

    /// A planner that cannot be built is refused at admission with the reason.
    #[test]
    fn predictive_controllers_that_cannot_be_built_are_refused_with_the_reason() {
        let good = scene([1.0, 0.0], 0.0, LIMITS, 1.0);
        for (old, new, reason) in [
            (
                r#""state_cost": [[4, 0], [0, 1]]"#,
                r#""state_cost": [[4, 1], [0, 1]]"#,
                "must be symmetric",
            ),
            (r#""horizon": 16"#, r#""horizon": 0"#, "horizon"),
            (r#""horizon": 16"#, r#""horizon": 16.5"#, "horizon"),
            (
                r#""input_limits": [[-1, 1]]"#,
                r#""input_limits": [[1, -1]]"#,
                "is above high",
            ),
            (
                r#""input_limits": [[-1, 1]]"#,
                r#""input_limits": [[-1, 1], [-1, 1]]"#,
                "one [low, high] per input",
            ),
            (r#""weights": [0, 1]"#, r#""weights": [1]"#, "weights"),
            (
                r#""lower": -0.3, "upper": 0.3"#,
                r#""lower": 0.3, "upper": -0.3"#,
                "is above upper",
            ),
            (
                r#""horizon": 16"#,
                r#""horizon": 16, "qp_iterations": 0"#,
                "qp_iterations",
            ),
            (
                r#""horizon": 16"#,
                r#""horizon": 16, "refuse_infeasible": 1"#,
                "a boolean",
            ),
            (
                r#""horizon": 16"#,
                r#""horizon": 16, "gain": 2"#,
                "unsupported field",
            ),
            (
                r#""b": [[0], [0.5]]"#,
                r#""b": [[0, 1], [0.5, 1]]"#,
                "input_cost",
            ),
        ] {
            let text = good.replace(old, new);
            assert_ne!(text, good, "{old}");
            let error = fs_cli::SystemScene::from_text(&text, "invalid-planner.json")
                .err()
                .unwrap_or_else(|| panic!("{new} was admitted"));
            assert!(error.message.contains(reason), "{new}: {error}");
        }
        let error =
            fs_cli::SystemScene::from_text(&adaptive(&good, 1, true), "adaptive-planner.json")
                .err()
                .unwrap();
        assert!(
            error.message.contains("held move and sample events"),
            "{error}"
        );
    }
}

mod robust {
    use fs_control::hinf::{
        HinfConfig, HinfSynthesisReport, MixedSensitivityWeights, compute_siso_loop_margins,
        frequency_response, synthesize_hinf,
    };
    use fs_control::linearize::{DenseMat, LinearModel};

    use super::{element, example, probe, run_binary, scene_context, value};

    const EXAMPLE: &str = "robust_stirrer.json";
    const PERIOD: f64 = 0.001_953_125;
    const LIMIT: f64 = 1.92;
    const BEARING: f64 = 0.002;
    /// The example's controller, as the example writes it.
    const SPEED: &str = r#"    "speed": {
      "kind": "robust_controller", "sample_period_s": 0.001953125,
      "a": [[-200, 0], [42, -8.484]], "b": [[200], [0]], "c": [[0, 1]],
      "bandwidth_rad_s": 20, "steady_state_error_floor": 0.01, "control_weight": 0.1,
      "low_freq_uncertainty": 0.1, "high_freq_uncertainty": 2,
      "uncertainty_crossover_rad_s": 200, "sensor_noise_weight": 0.01,
      "input_limits": [[-1.92, 1.92]]
    }"#;

    /// The plant the example designs for: the torque lags its command by
    /// 5 ms and turns the rotor against the stand through their reduced
    /// inertia, 1/42 kg m^2, against the paddle's and the bearing's drag,
    /// 0.202 N m s/rad.
    fn plant() -> LinearModel {
        LinearModel {
            a: DenseMat::from_row_major(2, 2, vec![-200.0, 0.0, 42.0, -8.484]).unwrap(),
            b: DenseMat::from_row_major(2, 1, vec![200.0, 0.0]).unwrap(),
            c: DenseMat::from_row_major(1, 2, vec![0.0, 1.0]).unwrap(),
            d: DenseMat::zeros(1, 1),
            x_eq: vec![0.0; 2],
            u_eq: vec![0.0],
            y_eq: vec![0.0],
            dt_s: None,
            equilibrium_residual: 0.0,
        }
    }

    /// The example's design, made here through fs-control.
    fn design() -> HinfSynthesisReport {
        let weights = MixedSensitivityWeights {
            bandwidth_rad_s: 20.0,
            steady_state_error_floor: 0.01,
            control_weight: 0.1,
            low_freq_uncertainty: 0.1,
            high_freq_uncertainty: 2.0,
            uncertainty_crossover_rad_s: 200.0,
            sensor_noise_weight: 0.01,
        };
        let generalized = weights.build_generalized_plant(&plant()).unwrap();
        synthesize_hinf(&generalized, HinfConfig::default()).unwrap()
    }

    /// The controller alone, reading a 10 Hz sine as its measurement.
    fn alone(duration: f64) -> String {
        format!(
            r#"{{
  "schema": "frankensim.system.v0",
  "duration_s": {duration},
  "step_s": 0.000244140625,
  "sample_every_s": 0.03125,
  "elements": {{
{SPEED}
  }},
  "connections": [
    {{"prescribe": "speed.reference", "value": 5}},
    {{"prescribe": "speed.measurement",
      "value": {{"sine": {{"amplitude": 3, "frequency_hz": 10, "offset": 4}}}}}},
    {{"prescribe": "speed.feedforward", "value": 1}}
  ]
}}"#
        )
    }

    /// The final speed of the stirrer's rotor against its stand: the drive
    /// holds the torque it is asked for, so the paddle's and the bearing's
    /// drag `d` meets the controller's gain at zero frequency, `k0`, which the
    /// bilinear map keeps.
    fn settled(target: f64, k0: f64, d: f64) -> f64 {
        target * k0 / (k0 + d)
    }

    /// The controller's gain at zero frequency.
    fn dc_gain(report: &HinfSynthesisReport) -> f64 {
        let law = &report.controller;
        let (real, _) = frequency_response(&law.a, &law.b, &law.c, &law.d, 0.0).unwrap();
        real.get(0, 0)
    }

    /// Fed a sine, the element holds at each sample what the design's
    /// bilinear recurrence gives, plus the feedforward, clamped to its limit,
    /// and reports the bound and margins of its design.
    #[test]
    fn the_robust_controller_holds_its_designs_recurrence_and_reports_its_certificate() {
        let report = design();
        let margins = compute_siso_loop_margins(&plant(), &report.controller, 400).unwrap();
        let mut law = report.controller.to_discrete_tustin(PERIOD).unwrap();
        let mut scene = fs_cli::SystemScene::from_text(&alone(0.0625), "alone.json").unwrap();
        let (mut control, mut samples, mut limited) = (0.0_f64, 0_u32, 0_u32);
        scene_context(|cx, _| {
            while !scene.is_finished() {
                let start = scene.time_s();
                if start >= f64::from(samples) * PERIOD {
                    let measured = 4.0 + 3.0 * (std::f64::consts::TAU * 10.0 * start).sin();
                    let raw = law.step(&[5.0 - measured]).unwrap()[0] + 1.0;
                    control = raw.clamp(-LIMIT, LIMIT);
                    limited += u32::from(control != raw);
                    samples += 1;
                }
                assert!(scene.advance(f64::MAX, cx).unwrap());
                let held = probe(&scene, "speed.control0");
                assert!(
                    (held - control).abs() <= 1e-9 * (1.0 + control.abs()),
                    "{held} != {control} at {start} s"
                );
                assert_eq!(probe(&scene, "speed.samples"), f64::from(samples));
                assert_eq!(probe(&scene, "speed.limited_samples"), f64::from(limited));
            }
        });
        eprintln!(
            "{limited} of {samples} samples limited; gamma {} (peak {} at {} rad/s); gain margin \
             {} dB at {:?} rad/s, phase margin {} degrees at {:?} rad/s",
            report.gamma_bound,
            report.achieved_hinf_norm,
            report.peak_frequency_rad_s,
            margins.gain_margin_db,
            margins.phase_crossover_rad_s,
            margins.phase_margin_deg,
            margins.gain_crossover_rad_s,
        );
        assert_eq!(samples, 32);
        assert!(limited > 0 && limited < samples, "{limited} of {samples}");
        assert!(report.achieved_hinf_norm <= report.gamma_bound);
        for (key, expected) in [
            ("gamma_bound", report.gamma_bound),
            ("achieved_norm", report.achieved_hinf_norm),
            ("peak_frequency_rad_s", report.peak_frequency_rad_s),
            ("model_error_bound", report.guaranteed_model_error_bound),
            ("gain_margin_db", margins.gain_margin_db),
            (
                "phase_crossover_rad_s",
                margins.phase_crossover_rad_s.unwrap(),
            ),
            ("phase_margin_deg", margins.phase_margin_deg),
            (
                "gain_crossover_rad_s",
                margins.gain_crossover_rad_s.unwrap(),
            ),
        ] {
            assert_eq!(probe(&scene, &format!("speed.{key}")), expected, "{key}");
        }
    }

    /// Designed for a paddle of 0.2 N m s/rad on a stand of 0.5 kg m^2, the
    /// controller brings the nonlinear drive to the speed at which each
    /// plant's drag meets its gain, for paddles of 0.1 and 0.3 and stands of
    /// 0.25 and 1, with the current held near its limit at the start.
    #[test]
    fn the_stirrer_settles_where_each_plants_drag_meets_the_controllers_gain() {
        let k0 = dc_gain(&design());
        let text = std::fs::read_to_string(example(EXAMPLE)).unwrap();
        assert!(text.contains(SPEED), "the example's controller changed");
        for (paddle, stand) in [(0.2, 0.5), (0.1, 0.25), (0.1, 1.0), (0.3, 0.25), (0.3, 1.0)] {
            let changed = text
                .replace(
                    r#""damping_n_m_s_rad": 0.2"#,
                    &format!(r#""damping_n_m_s_rad": {paddle}"#),
                )
                .replace(
                    r#""stator_inertia_kg_m2": 0.5"#,
                    &format!(r#""stator_inertia_kg_m2": {stand}"#),
                );
            let mut scene = fs_cli::SystemScene::from_text(&changed, &example(EXAMPLE)).unwrap();
            let mut peak = 0.0_f64;
            scene_context(|cx, _| {
                while !scene.is_finished() {
                    assert!(scene.advance(f64::MAX, cx).unwrap());
                    let current = probe(&scene, "motor.d_current_a")
                        .hypot(probe(&scene, "motor.q_current_a"));
                    peak = peak.max(current);
                }
            });
            let drag = paddle + BEARING;
            let (speed, torque) = (
                probe(&scene, "motor.relative_rad_s"),
                probe(&scene, "motor.torque_command_n_m"),
            );
            let expected = settled(5.0, k0, drag);
            eprintln!(
                "paddle {paddle}, stand {stand}: {speed} rad/s (settles at {expected}), \
                 {torque} N m, peak {peak} A, a limit in {} of {} samples",
                probe(&scene, "speed.limited_samples"),
                probe(&scene, "speed.samples"),
            );
            assert!((speed - expected).abs() < 1e-3, "{speed} != {expected}");
            assert!(
                (torque - drag * speed).abs() < 1e-3,
                "{torque} != {}",
                drag * speed
            );
            assert!(peak < 8.08, "{peak} A");
            assert!(probe(&scene, "speed.limited_samples") > 0.0);
        }
    }

    /// The example is run into a ledger and explained, its target is moved,
    /// and it is run again: the stirrer settles where its drag meets the
    /// controller's gain each time, and the report gives the design's bound
    /// and margins.
    #[test]
    fn the_stirrer_example_is_run_explained_changed_and_run_again() {
        let k0 = dc_gain(&design());
        let text = std::fs::read_to_string(example(EXAMPLE)).unwrap();
        let moved = text.replace(
            r#""prescribe": "speed.reference", "value": 5"#,
            r#""prescribe": "speed.reference", "value": 3"#,
        );
        assert_ne!(moved, text);
        let end = |name: &str, text: &str| {
            let scene = crate::scratch(name, text);
            let ledger = scene.with_file_name("stirred.db");
            let ledger = ledger.to_str().unwrap();
            let (code, out, stderr) = run_binary(&["run", scene.to_str().unwrap(), ledger]);
            assert_eq!(code, 0, "{stderr}");
            let id = out
                .lines()
                .chain(stderr.lines())
                .find_map(|line| {
                    line.strip_prefix("run=")
                        .or_else(|| line.strip_prefix("ledger_run_id="))
                })
                .unwrap_or_else(|| panic!("no run is named in {out}{stderr}"));
            let (code, explained, stderr) = run_binary(&["explain", id, ledger]);
            assert_eq!(code, 0, "{stderr}");
            assert!(
                explained.contains("bound and margins are those of its design"),
                "{explained}"
            );
            let (code, json, stderr) = run_binary(&["--json", "system", scene.to_str().unwrap()]);
            assert_eq!(code, 0, "{stderr}");
            value(&json, &element("motor"), "relative_rad_s")
        };
        let drag = 0.2 + BEARING;
        let (five, three) = (end("given.json", &text), end("moved.json", &moved));
        eprintln!("settled at {five} and, moved, at {three} rad/s");
        assert!((five - settled(5.0, k0, drag)).abs() < 1e-3, "{five}");
        assert!((three - settled(3.0, k0, drag)).abs() < 1e-3, "{three}");

        let (code, words, stderr) = run_binary(&["system", &example(EXAMPLE)]);
        assert_eq!(code, 0, "{stderr}");
        let from = words.find("Robust controller speed:").expect("a paragraph");
        eprintln!("{}", &words[from..]);
        for said in [
            "by the small-gain theorem",
            "gain margin",
            "phase margin",
            "a limit held its output in",
        ] {
            assert!(words[from..].contains(said), "{said}: {words}");
        }
    }

    /// A design that cannot be made, or a controller that cannot be built,
    /// is refused with its reason.
    #[test]
    fn robust_controllers_that_cannot_be_designed_are_refused_with_the_reason() {
        let good = alone(0.0625);
        for (old, new, reason) in [
            (
                r#""c": [[0, 1]]"#,
                r#""c": [[0, 1], [1, 0]]"#,
                "one measurement per input",
            ),
            (
                r#""steady_state_error_floor": 0.01"#,
                r#""steady_state_error_floor": 1"#,
                "above 0 and below 1",
            ),
            (
                r#""high_freq_uncertainty": 2"#,
                r#""high_freq_uncertainty": 0.05"#,
                "above low_freq_uncertainty",
            ),
            (r#""bandwidth_rad_s": 20, "#, "", "missing bandwidth_rad_s"),
            (
                r#""input_limits": [[-1.92, 1.92]]"#,
                r#""input_limits": [[-1.92, 1.92]], "gamma_max": 0.5"#,
                "no feasible H-infinity controller",
            ),
            (
                r#""input_limits": [[-1.92, 1.92]]"#,
                r#""input_limits": [[-1.92, 1.92], [-1, 1]]"#,
                "one [low, high] per input",
            ),
            (
                r#""input_limits": [[-1.92, 1.92]]"#,
                r#""input_limits": [[-1.92, 1.92]], "horizon": 16"#,
                "unsupported field",
            ),
        ] {
            let text = good.replace(old, new);
            assert_ne!(text, good, "{old}");
            let error = fs_cli::SystemScene::from_text(&text, "invalid-robust.json")
                .err()
                .unwrap_or_else(|| panic!("{new} was admitted"));
            assert!(error.message.contains(reason), "{new}: {error}");
        }
    }
}
