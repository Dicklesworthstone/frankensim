//! G1/G3: `synchronous_drive`, `gear_pair` and `wound_field_machine` scenes.
//! A scene's drive does what fs-control's drive does under the same torques;
//! the energy its stores give up is the work and heat it reports; gears divide
//! speed and multiply torque by their tooth counts; a held output runs into
//! the current limit. A wound-field machine on its supply turns in step at the
//! torque, currents and powers of its d-q equations, and swings after a load
//! step as those equations, integrated by the test, say. On a torque command
//! the drive is fs-control's torque drive, and a planner that asks for more
//! torque than the current allows gets the current limit's torque, under
//! which a reaction wheel spins up as a constant torque spins it. No measured
//! motor is compared.

use fs_control::speed::{ShaftPowerLimits, SpeedControllerParameters};
use fs_control::synchronous::CurrentControllerParameters;
use fs_control::synchronous_drive::{
    BatteryParameters, HEAT_PORTS, InverterParameters, SolveBudget, SolveControls,
    SynchronousBatteryDrive, SynchronousDriveParameters, SynchronousDriveStart,
    SynchronousMotorParameters,
};
use fs_ports::component::{Component as _, Proposal};

use super::{example, refused, run_binary, scene_context, scratch, value};

const EXAMPLE: &str = "synchronous_drive_gears.json";
const CARD: &str = "iso1996-method-c-spur-20t-40t.fsintpk";
const TS: f64 = 2e-4;
/// The card's stiffness, `20e9 N/m^2 * face * base radius^2` of the driver.
const STIFFNESS: f64 = 105_962.666_587_138_69;

fn run(text: &str) -> fs_cli::SystemScene {
    let mut scene = fs_cli::SystemScene::from_text(text, "drive.json").unwrap();
    scene_context(|cx, _| scene.run(cx).unwrap());
    scene
}

fn probe(scene: &fs_cli::SystemScene, path: &str) -> f64 {
    scene
        .probe(path)
        .unwrap()
        .unwrap_or_else(|| panic!("{path} is null"))
}

/// The example's drive in SI fields.
const DRIVE: &str = r#""drive": {"kind": "synchronous_drive",
      "battery": {"capacity_c": 7200, "soc_voltage": [[0, 20], [0.5, 24], [1, 26]],
        "series_resistance_ohm": 0.05, "polarization_resistance_ohm": 0.08,
        "polarization_capacitance_f": 5, "bus_capacitance_f": 0.1},
      "lead_resistance_ohm": 0.03,
      "inverter": {"dc_capacitance_f": 0.15, "high_on_resistance_ohm": [0.01, 0.012, 0.014],
        "low_on_resistance_ohm": [0.014, 0.01, 0.012]},
      "motor": {"d_inductance_h": 0.01, "q_inductance_h": 0.014, "winding_resistance_ohm": 0.2,
        "pm_flux_linkage_wb": 0.08, "pole_pairs": 3, "rotor_inertia_kg_m2": 0.025,
        "stator_inertia_kg_m2": 0.07, "bearing_drag_nm_s_per_rad": 0.002},
      "speed": {"sample_period_s": 2e-4, "proportional_gain_nm_s_per_rad": 0.4,
        "integral_gain_nm_per_rad": 4, "anti_windup_time_s": 0.05,
        "positive_torque_limit_nm": 3, "negative_torque_limit_nm": 3,
        "motoring_power_w": 60, "regeneration_power_w": 15},
      "current": {"proportional_gain_ohm": [2, 2], "integral_gain_ohm_per_s": [200, 200],
        "anti_windup_time_s": [0.002, 0.002], "current_limit_a": 8},
      "start": {"soc": 0.75, "battery_bus_v": 25}}"#;

/// fs-control's drive with the numbers of [`DRIVE`].
fn parameters() -> SynchronousDriveParameters {
    SynchronousDriveParameters {
        capacity_c: 7200.0,
        soc_voltage: vec![(0.0, 20.0), (0.5, 24.0), (1.0, 26.0)],
        battery: BatteryParameters {
            series_resistance_ohm: 0.05,
            polarization_resistance_ohm: 0.08,
            polarization_capacitance_f: 5.0,
            bus_capacitance_f: 0.1,
        },
        lead_resistance_ohm: 0.03,
        inverter: InverterParameters {
            dc_capacitance_f: 0.15,
            high_on_resistance_ohm: [0.01, 0.012, 0.014],
            low_on_resistance_ohm: [0.014, 0.01, 0.012],
        },
        motor: SynchronousMotorParameters {
            d_inductance_h: 0.01,
            q_inductance_h: 0.014,
            winding_resistance_ohm: 0.2,
            pm_flux_linkage_wb: 0.08,
            pole_pairs: 3,
            rotor_inertia_kg_m2: 0.025,
            stator_inertia_kg_m2: 0.07,
            bearing_drag_nm_s_per_rad: 0.002,
        },
        controls: SolveControls {
            solve: SolveBudget {
                relative: 2e-11,
                absolute: 2e-12,
                max_iterations: 40,
            },
            backtracking_halvings: 8,
            absolute_energy_tolerance_j: 2e-9,
            relative_energy_tolerance: 2e-10,
        },
        speed: SpeedControllerParameters {
            sample_period_s: TS,
            proportional_gain_nm_s_per_rad: 0.4,
            integral_gain_nm_per_rad: 4.0,
            anti_windup_time_s: 0.05,
        },
        current: CurrentControllerParameters {
            sample_period_s: TS,
            pole_pairs: 3,
            winding_resistance_ohm: 0.2,
            proportional_gain_ohm: [2.0; 2],
            integral_gain_ohm_per_s: [200.0; 2],
            anti_windup_time_s: [0.002; 2],
            current_limit_a: 8.0,
        },
        limits: ShaftPowerLimits {
            positive_torque_limit_nm: 3.0,
            negative_torque_limit_nm: 3.0,
            motoring_power_w: 60.0,
            regeneration_power_w: 15.0,
        },
        d_current_a: 0.0,
    }
}

/// Every heat port of `drive` held at 300 K.
fn cold_drive() -> String {
    HEAT_PORTS
        .iter()
        .map(|port| format!(",\n    {{\"prescribe\": \"drive.{port}\", \"temperature_k\": 300}}"))
        .collect()
}

/// The drive, its stator on a mount, and `gears` to an output shaft whose far
/// side is `load`.
fn geared(gears: &str, elements: &str, load: &str, duration_s: f64) -> String {
    format!(
        r#"{{"schema": "frankensim.system.v0", "duration_s": {duration_s}, "step_s": {TS},
  "sample_every_s": 0.1,
  "elements": {{{DRIVE},
    "mount": {{"kind": "torsion_spring", "stiffness_n_m_rad": 200}},
    "rubber": {{"kind": "rotary_damper", "damping_n_m_s_rad": 2}},
    "gears": {{"kind": "gear_pair", {gears}}}{elements}}},
  "connections": [
    {{"prescribe": "drive.target_speed", "relative_speed_rad_s": 40}},
    {{"join": ["drive.rotor", "gears.shaft_a"]}},
    {{"join": ["drive.stator", "mount.a", "rubber.a"]}},
    {{"prescribe": "mount.b", "angular_velocity_rad_s": 0}},
    {{"prescribe": "rubber.b", "angular_velocity_rad_s": 0}},
    {{"prescribe": "rubber.heat", "temperature_k": 300}},
    {{"prescribe": "gears.heat", "temperature_k": 300}},
    {load}{}]}}"#,
        cold_drive()
    )
}

fn teeth(driven: u32) -> String {
    format!(
        r#""teeth_driver": 20, "teeth_driven": {driven}, "module_m": 0.002,
    "pressure_angle_rad": {}, "face_width_m": 0.015, "mesh_stiffness_n_m_rad": {STIFFNESS}"#,
        20.0_f64.to_radians()
    )
}

const TURNING: [&str; 2] = [
    r#",
    "output": {"kind": "inertia", "inertia_kg_m2": 0.05},
    "load": {"kind": "rotary_damper", "damping_n_m_s_rad": 0.04}"#,
    r#"{"join": ["output.p", "gears.shaft_b", "load.a"]},
    {"prescribe": "load.b", "angular_velocity_rad_s": 0},
    {"prescribe": "load.heat", "temperature_k": 300}"#,
];

#[test]
fn a_drive_in_a_scene_does_what_the_control_crate_drive_does() {
    let text = format!(
        r#"{{"schema": "frankensim.system.v0", "duration_s": 0.8, "step_s": {TS},
  "sample_every_s": 0.1, "elements": {{{DRIVE}}},
  "connections": [
    {{"prescribe": "drive.target_speed", "relative_speed_rad_s": 20}},
    {{"prescribe": "drive.rotor", "torque_n_m": -0.2}},
    {{"prescribe": "drive.stator", "torque_n_m": 0.1}}{}]}}"#,
        cold_drive()
    );
    let scene = run(&text);

    let drive = SynchronousBatteryDrive::new(parameters()).unwrap();
    let mut state = drive
        .start(SynchronousDriveStart {
            soc: 0.75,
            polarization_v: 0.0,
            battery_bus_v: 25.0,
            inverter_bus_v: 25.0,
            current_dq_a: [0.0; 2],
            angle_rad: 0.0,
            shaft_rad_s: [0.0; 2],
        })
        .unwrap();
    let mut inputs = [300.0; 14];
    inputs[..2].copy_from_slice(&[-0.2, 0.1]);
    inputs[13] = 20.0;
    scene_context(|cx, _| {
        for _ in 0..4000 {
            let mut next = state;
            let mut outputs = [0.0; 13];
            match drive.propose(&state, TS, &inputs, &mut next, &mut outputs, cx) {
                Ok(Proposal::Step(_)) => state = next,
                other => panic!("{other:?}"),
            }
        }
    });
    let reference = drive.read(&state).unwrap();
    assert!(reference.shaft_rad_s[0] > 1.0 && reference.current_dq_a[1] > 0.5);
    for (path, expected) in [
        ("rotor_rad_s", reference.shaft_rad_s[0]),
        ("stator_rad_s", reference.shaft_rad_s[1]),
        ("q_current_a", reference.current_dq_a[1]),
        ("phase_b_current_a", reference.phase_current_a[1]),
        ("soc", reference.soc),
        ("inverter_bus_v", reference.inverter_bus_v),
        ("lead_current_a", reference.lead_current_a),
        ("motor_torque_n_m", reference.electromagnetic_torque_nm),
        ("heat_winding_j", reference.heat_j[3]),
        ("heat_c_low_j", reference.heat_j[10]),
        ("rotor_work_out_j", -reference.shaft_work_j[0]),
    ] {
        let computed = probe(&scene, &format!("drive.{path}"));
        assert!(
            (computed - expected).abs() <= 1e-9 * expected.abs().max(1e-3),
            "{path}: {computed}, the drive itself has {expected}"
        );
    }
}

#[test]
fn doubling_the_gear_ratio_halves_the_output_speed_and_doubles_the_torque() {
    let mut speeds = Vec::new();
    for driven in [40_u32, 80] {
        // The teeth damp their own spring. Without damping they still ring
        // after 5 s, and the torque at one instant is off the load's by 2 %.
        let damped = format!("{}, \"mesh_damping_n_m_s_rad\": 5", teeth(driven));
        let scene = run(&geared(&damped, TURNING[0], TURNING[1], 5.0));
        let ratio = f64::from(driven) / 20.0;
        let at = |path: &str| probe(&scene, path);
        assert!((at("gears.ratio") - ratio).abs() < 1e-12);
        assert!((at("drive.relative_rad_s") - 40.0).abs() < 1e-4 * 40.0);
        let (output, torques) = (
            at("output.angular_velocity_rad_s"),
            [at("gears.driver_torque_n_m"), at("gears.driven_torque_n_m")],
        );
        eprintln!("{driven} teeth: {output} rad/s, torques {torques:?} N m");
        // The gears turn opposite ways, and the load's own law gives its torque.
        assert!((output * ratio / 40.0 + 1.0).abs() < 1e-4, "{output}");
        assert!((torques[1] / torques[0] / ratio - 1.0).abs() < 1e-9);
        assert!((torques[1] / (0.04 * output) - 1.0).abs() < 1e-3);
        // Base radius 20 mm cos 20 deg.
        let normal_n = torques[0].abs() / (0.02 * 20.0_f64.to_radians().cos());
        assert!((at("gears.tooth_force_n") / normal_n - 1.0).abs() < 1e-12);
        speeds.push(output);
    }
    assert!((speeds[0] / speeds[1] - 2.0).abs() < 1e-4, "{speeds:?}");
}

#[test]
fn the_energy_the_battery_gives_is_the_work_and_heat_that_come_out() {
    let scene = run(&geared(&teeth(40), TURNING[0], TURNING[1], 3.0));
    let ledger = scene.ledger();
    let drive = ledger
        .nodes
        .iter()
        .find(|node| node.name == "drive")
        .expect("the drive's account");
    let at = |path: &str| probe(&scene, path);
    let given_j = -drive.stored_change_j.value();
    let work_j = at("drive.rotor_work_out_j") + at("drive.stator_work_out_j");
    let heat_j = at("drive.heat_j");
    eprintln!("stores gave {given_j} J: {work_j} J of work, {heat_j} J of heat");
    assert!(given_j > 20.0 && work_j > 0.5 * given_j && heat_j > 0.0);
    assert!((work_j + heat_j - given_j).abs() < 1e-6 * given_j);
    assert!((at("drive.drawn_from_storage_j") - given_j).abs() < 1e-6 * given_j);
    // The work is in the turning output and the damper that brakes it.
    let output_j = 0.5 * 0.05 * at("output.angular_velocity_rad_s").powi(2);
    let account = |name: &str| {
        ledger
            .nodes
            .iter()
            .find(|node| node.name == name)
            .map_or(f64::NAN, |node| {
                node.dissipated_j.value() + node.stored_change_j.value()
            })
    };
    let spent_j = account("load")
        + account("output")
        + account("mount")
        + account("rubber")
        + account("gears");
    assert!((account("output") - output_j).abs() < 1e-9 * output_j);
    assert!((spent_j - work_j).abs() < 1e-6 * work_j, "{spent_j}");
    assert!(ledger.energy_residual_j().abs() < 1e-6 * given_j);
    // An undamped mesh makes no heat.
    assert!(at("gears.heat_w").abs() < 1e-12);
}

#[test]
fn a_held_output_runs_the_motor_into_its_current_limit() {
    // The rotor comes to rest against the held wheel only because the teeth
    // damp their own spring; without damping it rings on it for ever.
    let damped = format!("{}, \"mesh_damping_n_m_s_rad\": 5", teeth(40));
    let scene = run(&geared(
        &damped,
        "",
        r#"{"prescribe": "gears.shaft_b", "angular_velocity_rad_s": 0}"#,
        3.0,
    ));
    let at = |path: &str| probe(&scene, path);
    let current_a = at("drive.d_current_a").hypot(at("drive.q_current_a"));
    let torque_nm = at("gears.driver_torque_n_m").abs();
    eprintln!("held: {current_a} A, {torque_nm} N m at the driver");
    assert!(at("drive.relative_rad_s").abs() < 1e-3);
    assert!(at("drive.current_limited_samples") > 0.5 * at("drive.samples"));
    // 8 A through 3 pole pairs of 0.08 Wb, and twice that behind the gears.
    assert!((current_a - 8.0).abs() < 0.01 * 8.0);
    assert!((torque_nm / (3.0 * 0.08 * 8.0) - 1.0).abs() < 0.01);
    assert!((at("gears.driven_torque_n_m").abs() / torque_nm - 2.0).abs() < 1e-9);
}

#[test]
fn the_example_reports_speed_current_temperatures_and_losses() {
    let (code, json, stderr) = run_binary(&["--json", "system", &example(EXAMPLE)]);
    assert_eq!(code, 0, "{stderr}");
    let read = |id: &str, key: &str| value(&json, &format!("\"id\":\"{id}\""), key);
    // Written with units, it is the SI scene of this file.
    let same = run(&geared(&teeth(40), TURNING[0], TURNING[1], 3.0));
    for (id, key) in [
        ("drive", "rotor_rad_s"),
        ("drive", "phase_c_current_a"),
        ("drive", "battery_bus_v"),
        ("drive", "heat_battery_polarization_j"),
        ("drive", "heat_a_high_j"),
        ("gears", "mesh_twist_rad"),
    ] {
        let expected = probe(&same, &format!("{id}.{key}"));
        let computed = read(id, key);
        assert!(
            (computed - expected).abs() <= 1e-8 * expected.abs().max(1e-6),
            "{id}.{key}: {computed} with units, {expected} in SI"
        );
    }
    assert!(json.contains("\"mesh_stiffness_card\":{\"pack_id\":"));
    assert!((read("gears", "mesh_stiffness_n_m_rad") / STIFFNESS - 1.0).abs() < 1e-12);
    // Each device warms by the heat that went into it over its heat capacity.
    let warmed = |id: &str, capacity: f64| capacity * (read(id, "temperature_k") - 293.15);
    let heat = |ports: &[&str]| -> f64 {
        ports
            .iter()
            .map(|port| read("drive", &format!("{port}_j")))
            .sum()
    };
    let battery_j = heat(&HEAT_PORTS[..2]);
    assert!((warmed("battery_pack", 400.0) / battery_j - 1.0).abs() < 1e-6);
    let stage_j = heat(&HEAT_PORTS[2..3]) + heat(&HEAT_PORTS[5..]);
    assert!((warmed("power_stage", 40.0) / stage_j - 1.0).abs() < 1e-6);

    let (code, words, stderr) = run_binary(&["system", &example(EXAMPLE)]);
    assert_eq!(code, 0, "{stderr}");
    let from = words.find("Motor drive drive:").expect("a paragraph");
    eprintln!("{}", &words[from..]);
    for says in ["A allowed", "became heat", "Gear pair gears, 2.0000 to 1"] {
        assert!(words[from..].contains(says), "no {says:?}");
    }
}

#[test]
fn gears_and_drives_that_cannot_be_built_are_refused_with_the_reason() {
    let card = format!(
        "\"pack\": \"{}/../../examples/assemblies/packs/{CARD}\"",
        env!("CARGO_MANIFEST_DIR")
    );
    let good = teeth(40);
    for (gears, reason) in [
        (good.replace("40", "40.5"), "whole number of teeth"),
        (
            good.replace("\"teeth_driver\": 20", "\"teeth_driver\": 8"),
            "cannot mesh",
        ),
        (
            format!("{good}, \"center_distance_m\": 0.07"),
            "cannot mesh",
        ),
        (good.replace(&format!("{STIFFNESS}"), "0"), "mesh"),
        (
            format!("{card}, \"teeth_driven\": 80"),
            "the card is for gears with gear_teeth_driven 40",
        ),
        (
            format!("{card}, \"mesh_stiffness_n_m_rad\": 1e5"),
            "are the card's",
        ),
    ] {
        let text = geared(&gears, TURNING[0], TURNING[1], 0.01);
        let (code, stderr) = refused("gears.json", &text);
        assert_ne!(code, 0);
        assert!(stderr.contains(reason), "{gears}: {stderr}");
    }
    let good = geared(&teeth(40), TURNING[0], TURNING[1], 0.01);
    for (old, new, reason) in [
        ("\"pole_pairs\": 3", "\"pole_pairs\": 0", "pole_pairs"),
        ("\"soc\": 0.75", "\"soc\": 1.5", "start"),
        ("\"lead_resistance_ohm\"", "\"lead_ohm\"", "lead_ohm"),
        (
            "\"step_s\": 0.0002",
            "\"step_s\": 0.0002, \"adaptive\": {\"order\": 2, \"min_step_s\": 1e-12, \
             \"max_attempts\": 32, \"tolerances\": {\"output.angular_velocity_rad_s\": \
             {\"absolute\": 1e-5, \"relative\": 0}}}",
            "its controllers sample at their own instants",
        ),
    ] {
        assert!(good.contains(old), "{old}");
        let (code, stderr) = refused("drive.json", &good.replace(old, new));
        assert_ne!(code, 0, "{new}");
        assert!(stderr.contains(reason), "{new}: {stderr}");
    }
}

/// The path a user takes: run, explain, change the gears, run again.
#[test]
fn the_example_is_run_explained_changed_and_run_again() {
    let text = std::fs::read_to_string(example(EXAMPLE)).unwrap();
    let card = format!(
        "{}/../../examples/assemblies/packs/{CARD}",
        env!("CARGO_MANIFEST_DIR")
    );
    let placed = text.replace(&format!("../assemblies/packs/{CARD}"), &card);
    assert_ne!(placed, text);
    let wider = placed.replace(
        &format!("\"pack\": \"{card}\""),
        "\"teeth_driver\": 20, \"teeth_driven\": 80, \"module\": \"2 mm\", \
         \"pressure_angle\": \"20 deg\", \"face_width\": \"15 mm\", \
         \"mesh_stiffness\": \"105962.66658713869 N*m\"",
    );
    assert_ne!(wider, placed);
    let output = |name: &str, text: &str| {
        let scene = scratch(name, text);
        let ledger = scene.with_file_name("drives.db");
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
        assert!(explained.contains("no_claim="), "{explained}");
        let (code, json, stderr) = run_binary(&["--json", "system", scene.to_str().unwrap()]);
        assert_eq!(code, 0, "{stderr}");
        value(&json, "\"id\":\"output_shaft\"", "angular_velocity_rad_s")
    };
    let (two, four) = (output("two.json", &placed), output("four.json", &wider));
    eprintln!("output shaft: {two} rad/s at 2:1, {four} rad/s at 4:1");
    assert!((two / four - 2.0).abs() < 1e-2);
}

/// `wound_field_machine` against the machine's d-q equations in the rotor's
/// frame, which these tests solve (the steady state) and integrate (a load
/// step) themselves; fs-phs steps the machine in the stator's alpha and beta
/// windings, so the two meet only through the physics.
mod wound_field {
    use super::{example, probe, refused, run, run_binary, scratch, value};

    const EXAMPLE: &str = "wound_field_motor.json";
    /// The example's machine: inductances [H], resistances [Ohm], pole pairs,
    /// inertias [kg m^2] and bearing drag [N m s/rad].
    const LD: f64 = 0.010;
    const LQ: f64 = 0.014;
    const LF: f64 = 0.5;
    const M: f64 = 0.02;
    const R: f64 = 0.2;
    const RF: f64 = 2.0;
    const POLES: f64 = 3.0;
    const JR: f64 = 0.025;
    const JS: f64 = 0.07;
    const DRAG: f64 = 0.002;
    /// Its supply: alpha and beta at 16 V and 120 rad/s electrical (40 rad/s
    /// of the rotor), the field at 8 V; the stator's stiff, damped mount; the
    /// load on the rotor [N m s/rad]; the step [s].
    const V: f64 = 16.0;
    const OMEGA: f64 = 120.0;
    const VF: f64 = 8.0;
    const MOUNT_K: f64 = 1.0e6;
    const MOUNT_C: f64 = 300.0;
    const LOAD: f64 = 0.04;
    const STEP: f64 = 1e-4;

    /// A steady state: the angle of the supply's voltage in the rotor's d-q
    /// frame and the stator currents there.
    #[derive(Clone, Copy)]
    struct Steady {
        angle_rad: f64,
        current_dq_a: [f64; 2],
    }

    /// The currents in step with the supply at voltage angle `delta`, the
    /// field at `VF / RF`, and their torque: `v_d = R i_d - OMEGA L_q i_q`,
    /// `v_q = R i_q + OMEGA (L_d i_d + M i_f)`.
    fn in_step(delta: f64) -> ([f64; 2], f64) {
        let field_a = VF / RF;
        let vd = V * delta.cos();
        let vq = V * delta.sin() - OMEGA * M * field_a;
        let det = R * R + OMEGA * OMEGA * LD * LQ;
        let id = (R * vd + OMEGA * LQ * vq) / det;
        let iq = (R * vq - OMEGA * LD * vd) / det;
        ([id, iq], POLES * (M * field_a * iq + (LD - LQ) * id * iq))
    }

    /// The steady state under a viscous `load`, by bisection on the branch
    /// where more angle gives more torque (the stable one): the torque that
    /// holds the rotor at `OMEGA / POLES` against its drag and the load.
    fn steady(load: f64) -> Steady {
        let need = (DRAG + load) * OMEGA / POLES;
        let (mut lo, mut hi) = (2.0_f64, 3.0_f64);
        assert!(in_step(lo).1 < need && in_step(hi).1 > need);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if in_step(mid).1 < need {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let angle_rad = 0.5 * (lo + hi);
        Steady {
            angle_rad,
            current_dq_a: in_step(angle_rad).0,
        }
    }

    /// The d, q and field currents of fluxes `[lambda_d, lambda_q, lambda_f]`.
    fn currents(state: &[f64; 7]) -> [f64; 3] {
        let det = LD * LF - M * M;
        [
            (LF * state[0] - M * state[2]) / det,
            state[1] / LQ,
            (LD * state[2] - M * state[0]) / det,
        ]
    }

    /// The d-q equations from `start` with the rotor on `load` and the stator
    /// on the mount, by fourth-order Runge-Kutta at a tenth of the scene's
    /// step: `[lambda_d, lambda_q, lambda_f, electrical angle of the rotor
    /// against the stator, rotor speed, stator speed, stator twist]`. The
    /// supply's angle in the rotor's frame is `OMEGA t + delta` less the
    /// rotor's electrical angle.
    fn dq_model(load: f64, start: Steady, duration_s: f64) -> [f64; 7] {
        let field_a = VF / RF;
        let [id, iq] = start.current_dq_a;
        let mut state = [
            LD * id + M * field_a,
            LQ * iq,
            M * id + LF * field_a,
            0.0,
            OMEGA / POLES,
            0.0,
            0.0,
        ];
        let rate = |t: f64, s: &[f64; 7]| -> [f64; 7] {
            let [id, iq, field] = currents(s);
            let supply = OMEGA * t + start.angle_rad - s[3];
            let electrical = POLES * (s[4] - s[5]);
            let torque = POLES * (s[0] * iq - s[1] * id);
            let drag = DRAG * (s[4] - s[5]);
            [
                V * supply.cos() - R * id + electrical * s[1],
                V * supply.sin() - R * iq - electrical * s[0],
                VF - RF * field,
                electrical,
                (torque - drag - load * s[4]) / JR,
                (drag - torque - MOUNT_K * s[6] - MOUNT_C * s[5]) / JS,
                s[5],
            ]
        };
        let along = |s: &[f64; 7], k: &[f64; 7], h: f64| -> [f64; 7] {
            std::array::from_fn(|i| s[i] + h * k[i])
        };
        let dt = 0.1 * STEP;
        for step in 0..(duration_s / dt).round() as u32 {
            let t = f64::from(step) * dt;
            let k1 = rate(t, &state);
            let k2 = rate(t + 0.5 * dt, &along(&state, &k1, 0.5 * dt));
            let k3 = rate(t + 0.5 * dt, &along(&state, &k2, 0.5 * dt));
            let k4 = rate(t + dt, &along(&state, &k3, dt));
            state = std::array::from_fn(|i| {
                state[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            });
        }
        state
    }

    /// The machine on its supply from `start`, its rotor on `load` and its
    /// stator on the mount, its heat into a body of 300 J/K.
    fn scene(load: f64, start: Steady, duration_s: f64) -> String {
        let [id, iq] = start.current_dq_a;
        let hz = OMEGA / std::f64::consts::TAU;
        let (alpha, beta) = (
            start.angle_rad + std::f64::consts::FRAC_PI_2,
            start.angle_rad,
        );
        format!(
            r#"{{"schema": "frankensim.system.v0", "duration_s": {duration_s}, "step_s": {STEP},
  "sample_every_s": 0.05,
  "elements": {{
    "motor": {{"kind": "wound_field_machine", "d_inductance_h": {LD}, "q_inductance_h": {LQ},
      "field_inductance_h": {LF}, "mutual_inductance_h": {M}, "winding_resistance_ohm": {R},
      "field_resistance_ohm": {RF}, "pole_pairs": {POLES}, "rotor_inertia_kg_m2": {JR},
      "stator_inertia_kg_m2": {JS}, "bearing_drag_nm_s_per_rad": {DRAG},
      "start": {{"current_dq_a": [{id}, {iq}], "field_current_a": {}, "shaft_rad_s": [{}, 0]}}}},
    "mount": {{"kind": "torsion_spring", "stiffness_n_m_rad": {MOUNT_K}}},
    "rubber": {{"kind": "rotary_damper", "damping_n_m_s_rad": {MOUNT_C}}},
    "load": {{"kind": "rotary_damper", "damping_n_m_s_rad": {load}}},
    "body": {{"kind": "heat_capacity", "capacity_j_k": 300, "temperature_k": 293.15}}}},
  "connections": [
    {{"prescribe": "motor.stator_alpha",
      "voltage_v": {{"sine": {{"amplitude": {V}, "frequency_hz": {hz}, "phase_rad": {alpha}}}}}}},
    {{"prescribe": "motor.stator_beta",
      "voltage_v": {{"sine": {{"amplitude": {V}, "frequency_hz": {hz}, "phase_rad": {beta}}}}}}},
    {{"prescribe": "motor.field", "voltage_v": {VF}}},
    {{"join": ["motor.rotor", "load.a"]}},
    {{"prescribe": "load.b", "angular_velocity_rad_s": 0}},
    {{"prescribe": "load.heat", "temperature_k": 300}},
    {{"join": ["motor.stator", "mount.a", "rubber.a"]}},
    {{"prescribe": "mount.b", "angular_velocity_rad_s": 0}},
    {{"prescribe": "rubber.b", "angular_velocity_rad_s": 0}},
    {{"prescribe": "rubber.heat", "temperature_k": 300}},
    {{"route": "motor.heat", "to": [["body.heat", 1.0]]}}]}}"#,
            VF / RF,
            OMEGA / POLES,
        )
    }

    /// Started at the steady state its d-q equations give, the machine stays
    /// there: its speed, torque and currents, and the power that comes in
    /// through its windings, leaves through its shaft and warms its body.
    #[test]
    fn a_wound_field_machine_turns_in_step_at_the_state_of_its_dq_equations() {
        let start = steady(LOAD);
        let scene = run(&scene(LOAD, start, 0.3));
        let speed = OMEGA / POLES;
        let [id, iq] = start.current_dq_a;
        let field_a = VF / RF;
        let delta = start.angle_rad;
        let power_in = V * (delta.cos() * id + delta.sin() * iq) + VF * field_a;
        let heat_w = R * (id * id + iq * iq) + RF * field_a * field_a + DRAG * speed * speed;
        for (key, expected, within) in [
            ("rotor_rad_s", speed, 1e-3),
            ("relative_rad_s", speed, 1e-3),
            ("stator_rad_s", 0.0, 1e-3),
            ("motor_torque_n_m", (DRAG + LOAD) * speed, 1e-3),
            ("d_current_a", id, 2e-3),
            ("q_current_a", iq, 2e-3),
            ("field_current_a", field_a, 1e-4),
            ("electrical_power_w", power_in, 0.1),
            ("heat_w", heat_w, 0.05),
            ("shaft_power_out_w", LOAD * speed * speed, 0.05),
        ] {
            let computed = probe(&scene, &format!("motor.{key}"));
            assert!(
                (computed - expected).abs() <= within,
                "{key}: {computed}, the d-q equations give {expected}"
            );
        }
        let warmed_j = 300.0 * (probe(&scene, "body.temperature_k") - 293.15);
        assert!(
            (warmed_j / (heat_w * 0.3) - 1.0).abs() < 1e-3,
            "the body took {warmed_j} J of {} J",
            heat_w * 0.3
        );
    }

    /// A heavier load than the start's swings the rotor back; at 0.5 s, in
    /// mid-swing, the scene is where the d-q equations say it is.
    #[test]
    fn a_heavier_load_swings_the_rotor_as_its_dq_equations_say() {
        let start = steady(LOAD);
        let heavier = 1.25 * LOAD;
        let scene = run(&scene(heavier, start, 0.5));
        let state = dq_model(heavier, start, 0.5);
        let [id, iq, field_a] = currents(&state);
        // Far from the start and from the heavier load's steady state.
        assert!((state[4] - OMEGA / POLES).abs() > 0.2, "{}", state[4]);
        assert!((iq - steady(heavier).current_dq_a[1]).abs() > 0.05, "{iq}");
        for (key, expected, within) in [
            ("rotor_rad_s", state[4], 1e-2),
            ("stator_rad_s", state[5], 1e-3),
            ("angle_rad", state[3] / POLES, 1e-3),
            ("d_current_a", id, 1e-2),
            ("q_current_a", iq, 1e-2),
            ("field_current_a", field_a, 1e-3),
            (
                "motor_torque_n_m",
                POLES * (state[0] * iq - state[1] * id),
                1e-2,
            ),
        ] {
            let computed = probe(&scene, &format!("motor.{key}"));
            assert!(
                (computed - expected).abs() <= within,
                "{key}: {computed}, the d-q equations give {expected}"
            );
        }
    }

    /// The path a user takes: run the example, explain the run, put a heavier
    /// load on the shaft, run again. The machine stays in step both times.
    #[test]
    fn the_wound_field_example_is_run_explained_changed_and_run_again() {
        let text = std::fs::read_to_string(example(EXAMPLE)).unwrap();
        let heavier = text.replace("\"damping_n_m_s_rad\": 0.04", "\"damping_n_m_s_rad\": 0.05");
        assert_ne!(heavier, text);
        let speed = |name: &str, text: &str| {
            let scene = scratch(name, text);
            let ledger = scene.with_file_name("machines.db");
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
            assert!(explained.contains("no_claim="), "{explained}");
            let (code, json, stderr) = run_binary(&["--json", "system", scene.to_str().unwrap()]);
            assert_eq!(code, 0, "{stderr}");
            // A v0 report names each element without an id.
            value(&json, "{\"name\":\"motor\"", "rotor_rad_s")
        };
        let (given, loaded) = (speed("given.json", &text), speed("heavier.json", &heavier));
        eprintln!("rotor: {given} rad/s as given, {loaded} rad/s under the heavier load");
        assert!((given - 40.0).abs() < 1e-3, "{given}");
        assert!(
            (loaded - 40.0).abs() < 2.0 && (loaded - given).abs() > 1e-2,
            "{loaded}"
        );

        let (code, words, stderr) = run_binary(&["system", &example(EXAMPLE)]);
        assert_eq!(code, 0, "{stderr}");
        let from = words
            .find("Wound-field machine motor:")
            .expect("a paragraph");
        eprintln!("{}", &words[from..]);
        for says in ["rpm against the stator", "became heat", "no damper winding"] {
            assert!(words[from..].contains(says), "no {says:?}");
        }
    }

    #[test]
    fn wound_field_machines_that_cannot_be_built_are_refused_with_the_reason() {
        let good = scene(LOAD, steady(LOAD), 0.01);
        for (old, new, reason) in [
            (
                "\"mutual_inductance_h\": 0.02",
                "\"mutual_inductance_h\": 0.08",
                "positive definite",
            ),
            ("\"pole_pairs\": 3", "\"pole_pairs\": 0", "pole_pairs"),
            (
                "\"field_resistance_ohm\": 2",
                "\"field_resistance_ohm\": -2",
                "field resistance",
            ),
            (
                "\"winding_resistance_ohm\"",
                "\"winding_ohm\"",
                "winding_ohm",
            ),
            ("\"field_current_a\"", "\"field_a\"", "field_a"),
            (
                "\"bearing_drag_nm_s_per_rad\": 0.002",
                "\"bearing_drag_nm_s_per_rad\": 0.002, \"backtracking_halvings\": 2.5",
                "backtracking_halvings",
            ),
            (
                "\"step_s\": 0.0001",
                "\"step_s\": 0.0001, \"adaptive\": {\"order\": 2, \"min_step_s\": 1e-12, \
                 \"max_attempts\": 32, \"tolerances\": {\"motor.rotor_rad_s\": \
                 {\"absolute\": 1e-5, \"relative\": 0}}}",
                "its winding fluxes and shaft momenta have no error metric here",
            ),
        ] {
            assert!(good.contains(old), "{old}");
            let (code, stderr) = refused("machine.json", &good.replace(old, new));
            assert_ne!(code, 0, "{new}");
            assert!(stderr.contains(reason), "{new}: {stderr}");
        }
    }
}

/// `synchronous_drive` on a torque command: fs-control's torque drive, the
/// speed loop left to another element of the scene.
mod torque {
    use fs_control::synchronous_drive::{SynchronousDriveStart, SynchronousTorqueDrive};
    use fs_ports::component::{Component as _, Proposal};

    use super::{
        DRIVE, TS, cold_drive, example, parameters, probe, refused, run, run_binary, scene_context,
        scratch, value,
    };

    const EXAMPLE: &str = "reaction_wheel.json";
    /// The example's wheel and the body it turns against [kg m^2].
    const ROTOR: f64 = 0.025;
    const BODY: f64 = 0.5;
    /// The wheel's bearing drag [N m s/rad].
    const DRAG: f64 = 0.002;
    /// The torque of its 8 A current limit through 3 pole pairs of 0.08 Wb.
    const LIMIT_TORQUE: f64 = 1.92;

    /// [`DRIVE`] on a torque command: no speed loop, and the current loop's
    /// period given with its gains.
    fn torque_drive() -> String {
        let from = DRIVE.find("\"speed\"").unwrap();
        let to = from + DRIVE[from..].find("},").unwrap() + 2;
        let drive = format!("{}{}", &DRIVE[..from], DRIVE[to..].trim_start())
            .replace(
                "\"synchronous_drive\",",
                "\"synchronous_drive\", \"command\": \"torque\",",
            )
            .replace(
                "\"current\": {",
                &format!("\"current\": {{\"sample_period_s\": {TS}, "),
            );
        assert!(!drive.contains("speed\":") && drive.contains("\"command\": \"torque\""));
        drive
    }

    #[test]
    fn a_drive_on_a_torque_command_in_a_scene_does_what_the_control_crate_drive_does() {
        let text = format!(
            r#"{{"schema": "frankensim.system.v0", "duration_s": 0.2, "step_s": {TS},
  "sample_every_s": 0.1, "elements": {{{}}},
  "connections": [
    {{"prescribe": "drive.torque_command", "torque_n_m": 1.5}},
    {{"prescribe": "drive.rotor", "torque_n_m": -0.2}},
    {{"prescribe": "drive.stator", "torque_n_m": 0.1}}{}]}}"#,
            torque_drive(),
            cold_drive()
        );
        let scene = run(&text);

        let drive = SynchronousTorqueDrive::new(parameters()).unwrap();
        let mut state = drive
            .start(SynchronousDriveStart {
                soc: 0.75,
                polarization_v: 0.0,
                battery_bus_v: 25.0,
                inverter_bus_v: 25.0,
                current_dq_a: [0.0; 2],
                angle_rad: 0.0,
                shaft_rad_s: [0.0; 2],
            })
            .unwrap();
        // Two shaft torques, eleven heat-port temperatures, the torque command.
        let mut inputs = [300.0; 14];
        inputs[..2].copy_from_slice(&[-0.2, 0.1]);
        inputs[13] = 1.5;
        scene_context(|cx, _| {
            for _ in 0..1000 {
                let mut next = state;
                let mut outputs = [0.0; 18];
                match drive.propose(&state, TS, &inputs, &mut next, &mut outputs, cx) {
                    Ok(Proposal::Step(_)) => state = next,
                    other => panic!("{other:?}"),
                }
            }
        });
        let reference = drive.read(&state).unwrap();
        assert!(reference.shaft_rad_s[0] > 1.0 && reference.current_dq_a[1] > 5.0);
        // 1.5 N m needs 6.25 A, inside the 8 A limit: the drive holds it all.
        assert!((reference.torque_command_nm - 1.5).abs() < 1e-12);
        for (path, expected) in [
            ("rotor_rad_s", reference.shaft_rad_s[0]),
            ("stator_rad_s", reference.shaft_rad_s[1]),
            ("q_current_a", reference.current_dq_a[1]),
            ("phase_b_current_a", reference.phase_current_a[1]),
            ("soc", reference.soc),
            ("inverter_bus_v", reference.inverter_bus_v),
            ("motor_torque_n_m", reference.electromagnetic_torque_nm),
            ("torque_command_n_m", reference.torque_command_nm),
            ("heat_winding_j", reference.heat_j[3]),
            ("rotor_work_out_j", -reference.shaft_work_j[0]),
        ] {
            let computed = probe(&scene, &format!("drive.{path}"));
            assert!(
                (computed - expected).abs() <= 1e-9 * expected.abs().max(1e-3),
                "{path}: {computed}, the drive itself has {expected}"
            );
        }
    }

    /// The planner of the example asks for up to 5 N m, believing its model;
    /// the drive's current limit holds the wheel to 1.92 N m, under which the
    /// wheel spins up against the body as a constant torque does, and then
    /// the planner holds 25 rad/s with the current that the bearing's drag
    /// needs. Nothing outside acts on the wheel and the body, so their angular
    /// momentum stays zero.
    #[test]
    fn a_planner_that_asks_more_than_the_current_allows_gets_the_limit_s_torque() {
        let text = std::fs::read_to_string(example(EXAMPLE)).unwrap();
        let mut scene = fs_cli::SystemScene::from_text(&text, &example(EXAMPLE)).unwrap();
        let reduced = ROTOR * BODY / (ROTOR + BODY);
        let (mut peak_a, mut marks) = (0.0_f64, Vec::new());
        scene_context(|cx, _| {
            while !scene.is_finished() {
                assert!(scene.advance(f64::MAX, cx).unwrap());
                let time_s = scene.time_s();
                let at = |path: &str| probe(&scene, path);
                let current_a = at("wheel.d_current_a").hypot(at("wheel.q_current_a"));
                peak_a = peak_a.max(current_a);
                if (0.06..0.25).contains(&time_s) {
                    assert!(at("planner.control0") > 5.0 - 1e-9, "at {time_s} s");
                    let held = at("wheel.torque_command_n_m");
                    assert!(
                        (held / LIMIT_TORQUE - 1.0).abs() < 1e-12,
                        "{held} at {time_s} s"
                    );
                    assert!(
                        (current_a / 8.0 - 1.0).abs() < 1e-2,
                        "{current_a} A at {time_s} s"
                    );
                }
                if [0.1, 0.2]
                    .get(marks.len())
                    .is_some_and(|&mark| time_s >= mark)
                {
                    marks.push((time_s, at("wheel.relative_rad_s")));
                }
            }
        });
        let at = |path: &str| probe(&scene, path);
        // Under a constant torque T, J w' = T - b w on the reduced inertia.
        assert_eq!(marks.len(), 2, "{marks:?}");
        let ((t1, w1), (t2, w2)) = (marks[0], marks[1]);
        let terminal = LIMIT_TORQUE / DRAG;
        let predicted = terminal - (terminal - w1) * (-DRAG * (t2 - t1) / reduced).exp();
        let speed = at("wheel.relative_rad_s");
        let momentum = ROTOR * at("wheel.rotor_rad_s") + BODY * at("wheel.stator_rad_s");
        let current_a = at("wheel.d_current_a").hypot(at("wheel.q_current_a"));
        eprintln!(
            "wheel: {w1} -> {w2} rad/s from {t1} to {t2} s (constant torque: {predicted}); \
             peak {peak_a} A; at the end {speed} rad/s, {current_a} A, body {} rad/s, \
             momentum {momentum} N m s; limited in {} of {} periods",
            at("wheel.stator_rad_s"),
            at("wheel.current_limited_samples"),
            at("wheel.samples"),
        );
        assert!(((w2 - w1) / (predicted - w1) - 1.0).abs() < 5e-3);
        assert!(peak_a < 8.0 * 1.01, "{peak_a} A");
        assert!((speed - 25.0).abs() < 1e-3, "{speed} rad/s");
        assert!(momentum.abs() < 1e-6 * ROTOR * at("wheel.rotor_rad_s").abs());
        // The drag's torque over the torque constant.
        assert!((current_a - DRAG * speed / (LIMIT_TORQUE / 8.0)).abs() < 1e-3);
        let limited = at("wheel.current_limited_samples");
        assert!(limited > 0.0 && limited < at("wheel.samples"));
        assert!(at("planner.limited_samples") > 0.0);
    }

    /// The path a user takes: run, explain, aim at another speed, run again.
    #[test]
    fn the_wheel_example_is_run_explained_changed_and_run_again() {
        let text = std::fs::read_to_string(example(EXAMPLE)).unwrap();
        let slower = text
            .replace("\"value\": [0.05, 25]", "\"value\": [0.03, 15]")
            .replace("\"value\": 0.05}", "\"value\": 0.03}");
        assert!(slower.contains("[0.03, 15]") && slower.contains("\"value\": 0.03}"));
        let output = |name: &str, text: &str| {
            let scene = scratch(name, text);
            let ledger = scene.with_file_name("wheel.db");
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
            for says in [
                "plans on the linear model",
                "averaged over a switching period",
            ] {
                assert!(explained.contains(says), "no {says:?} in {explained}");
            }
            let (code, words, stderr) = run_binary(&["system", scene.to_str().unwrap()]);
            assert_eq!(code, 0, "{stderr}");
            for says in [
                "Motor drive wheel:",
                "its current limit held it back in",
                "Predictive controller planner:",
                "a limit shaped the plan",
            ] {
                assert!(words.contains(says), "no {says:?} in {words}");
            }
            let (code, json, stderr) = run_binary(&["--json", "system", scene.to_str().unwrap()]);
            assert_eq!(code, 0, "{stderr}");
            value(&json, "{\"name\":\"wheel\"", "relative_rad_s")
        };
        let (fast, slow) = (output("fast.json", &text), output("slow.json", &slower));
        eprintln!("wheel against the body: {fast} rad/s, then {slow} rad/s");
        assert!((fast - 25.0).abs() < 1e-3 && (slow - 15.0).abs() < 1e-3);
    }

    #[test]
    fn drives_on_a_torque_command_that_cannot_be_built_are_refused_with_the_reason() {
        let good = std::fs::read_to_string(example(EXAMPLE)).unwrap();
        let period = "\"sample_period_s\": 0.000244140625, ";
        for (old, new, reason) in [
            (
                "\"command\": \"torque\"",
                "\"command\": \"current\"",
                "\"speed\" or \"torque\"",
            ),
            (period, "", "sample_period_s"),
            (
                "\"command\": \"torque\",",
                "\"command\": \"torque\", \"speed\": {},",
                "no speed loop",
            ),
            // On a speed command the speed loop's period is the current loop's.
            ("\"command\": \"torque\",", "", "sample_period_s"),
        ] {
            assert!(good.contains(old), "{old}");
            let (code, stderr) = refused("wheel.json", &good.replace(old, new));
            assert_ne!(code, 0, "{new}");
            assert!(stderr.contains(reason), "{new}: {stderr}");
        }
    }
}
