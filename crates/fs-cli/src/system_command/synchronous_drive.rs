//! `synchronous_drive`: fs-control's [`SynchronousBatteryDrive`], a battery,
//! its lead, an averaged three-phase inverter and a permanent-magnet
//! synchronous motor under speed and current control, as one element with two
//! shafts, eleven heat ports and the wanted speed as a signal. With
//! `"command": "torque"` it is fs-control's [`SynchronousTorqueDrive`] instead:
//! the same devices under current control alone, told the torque by a signal
//! from any controller of the scene, and publishing the speed, the torque and
//! the winding current that such a controller reads.
//!
//! The scene authors every device, the controllers and the start. The drive
//! samples its controllers once a control period and holds the three duties in
//! between, so `step_s` may be the period or shorter; no step crosses a sample.

use std::fmt::Write as _;

use fs_control::speed::{ShaftPowerLimits, SpeedControllerParameters};
use fs_control::synchronous::CurrentControllerParameters;
use fs_control::synchronous_drive::{
    BatteryParameters, HEAT_PORTS, InverterParameters, SolveBudget, SolveControls,
    SynchronousBatteryDrive, SynchronousDriveParameters, SynchronousDriveStart,
    SynchronousDriveState, SynchronousMotorParameters, SynchronousTorqueDrive,
    SynchronousTorqueDriveState,
};
use fs_ports::component::{Component as _, PortSpec};
use fs_system::{NodeId, System, SystemBuilder};

use super::battery::{knots, solve};
use super::motor_drive::{numbers, object};
use super::{J, Refusal, fields, index_below, number, number_or, speed_law};

/// fs-phs's test values for this drive, used when the scene gives none: the
/// Newton limits, the halvings of an update and the energy defect of a step.
const DEFAULT_SOLVE: SolveBudget = SolveBudget {
    relative: 2e-11,
    absolute: 2e-12,
    max_iterations: 40,
};
const DEFAULT_HALVINGS: f64 = 8.0;
const DEFAULT_ENERGY_TOLERANCE: [f64; 2] = [2e-9, 2e-10];

const FIELDS: [&str; 12] = [
    "kind",
    "command",
    "battery",
    "lead_resistance_ohm",
    "inverter",
    "motor",
    "speed",
    "current",
    "start",
    "solve",
    "backtracking_halvings",
    "energy_tolerance",
];
const CURRENTS: [&str; 5] = [
    "proportional_gain_ohm",
    "integral_gain_ohm_per_s",
    "anti_windup_time_s",
    "current_limit_a",
    "d_current_a",
];

/// What a loss is called in a report, in [`HEAT_PORTS`] order.
const LOSSES: [&str; 6] = [
    "battery resistance",
    "battery polarization",
    "lead",
    "motor winding",
    "bearing",
    "inverter switches",
];

/// What the drive is told: the wanted speed, which its own speed loop turns
/// into a torque, or the torque, from a controller elsewhere in the scene.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Command {
    Speed,
    Torque,
}

/// The drive again, to read its state with its owners' laws.
pub(super) enum Declared {
    Speed(SynchronousBatteryDrive),
    Torque(SynchronousTorqueDrive),
}

/// A `synchronous_drive` added to `builder` as `name` at its start.
pub(super) fn add(
    builder: &mut SystemBuilder,
    name: &str,
    definition: &J,
    what: &str,
) -> Result<(NodeId, Vec<PortSpec>, Declared), Refusal> {
    fields(definition, &FIELDS, what)?;
    let command = match definition.get("command").map(J::as_str) {
        None | Some(Some("speed")) => Command::Speed,
        Some(Some("torque")) => Command::Torque,
        Some(_) => return Err(format!("{what}.command: \"speed\" or \"torque\"").into()),
    };
    let parameters = parameters(definition, command, what)?;
    let refused = |error| format!("{what}: {error}");
    let started = |error| format!("{what}.start: {error}");
    let admitted = |error| Refusal::Admission(format!("{error}"));
    let start = start(definition, what)?;
    if command == Command::Torque {
        let drive = SynchronousTorqueDrive::new(parameters.clone()).map_err(refused)?;
        let state = drive.start(start).map_err(started)?;
        let declared = Declared::Torque(SynchronousTorqueDrive::new(parameters).map_err(refused)?);
        let ports = drive.ports().to_vec();
        let node = builder.add(name, drive, state).map_err(admitted)?;
        return Ok((node, ports, declared));
    }
    let drive = SynchronousBatteryDrive::new(parameters.clone()).map_err(refused)?;
    let state = drive.start(start).map_err(started)?;
    let declared = Declared::Speed(SynchronousBatteryDrive::new(parameters).map_err(refused)?);
    let ports = drive.ports().to_vec();
    let node = builder.add(name, drive, state).map_err(admitted)?;
    Ok((node, ports, declared))
}

fn parameters(
    definition: &J,
    command: Command,
    what: &str,
) -> Result<SynchronousDriveParameters, String> {
    let battery = object(definition, "battery", what)?;
    let cell = format!("{what}.battery");
    fields(battery, &super::motor_drive::CELL, &cell)?;
    let motor = motor(definition, what)?;
    let currents = object(definition, "current", what)?;
    let loops = format!("{what}.current");
    let (speed, limits) = if command == Command::Speed {
        fields(currents, &CURRENTS, &loops)?;
        let value = object(definition, "speed", what)?;
        let what = format!("{what}.speed");
        fields(value, &super::SPEED_LAW, &what)?;
        speed_law(value, &what)?
    } else {
        if definition.get("speed").is_some() {
            return Err(format!(
                "{what}.speed: a drive on a torque command has no speed loop; give \
                 current.sample_period_s"
            ));
        }
        fields(
            currents,
            &[&CURRENTS[..], &["sample_period_s"]].concat(),
            &loops,
        )?;
        let period = number(currents, "sample_period_s", &loops)?;
        // fs-control's torque drive reads neither a speed loop nor shaft
        // limits, and leaves both out of its identity; these only fill the
        // shared parameters.
        (
            SpeedControllerParameters {
                sample_period_s: period,
                proportional_gain_nm_s_per_rad: 0.0,
                integral_gain_nm_per_rad: 0.0,
                anti_windup_time_s: period,
            },
            ShaftPowerLimits {
                positive_torque_limit_nm: 0.0,
                negative_torque_limit_nm: 0.0,
                motoring_power_w: 0.0,
                regeneration_power_w: 0.0,
            },
        )
    };
    Ok(SynchronousDriveParameters {
        capacity_c: number(battery, "capacity_c", &cell)?,
        soc_voltage: knots(battery, &cell)?,
        battery: BatteryParameters {
            series_resistance_ohm: number(battery, "series_resistance_ohm", &cell)?,
            polarization_resistance_ohm: number(battery, "polarization_resistance_ohm", &cell)?,
            polarization_capacitance_f: number(battery, "polarization_capacitance_f", &cell)?,
            bus_capacitance_f: number(battery, "bus_capacitance_f", &cell)?,
        },
        lead_resistance_ohm: number(definition, "lead_resistance_ohm", what)?,
        inverter: inverter(definition, what)?,
        motor,
        controls: controls(definition, what)?,
        speed,
        current: CurrentControllerParameters {
            // Both loops run on one clock and know the motor they drive.
            sample_period_s: speed.sample_period_s,
            pole_pairs: motor.pole_pairs,
            winding_resistance_ohm: motor.winding_resistance_ohm,
            proportional_gain_ohm: numbers(currents, "proportional_gain_ohm", &loops)?,
            integral_gain_ohm_per_s: numbers(currents, "integral_gain_ohm_per_s", &loops)?,
            anti_windup_time_s: numbers(currents, "anti_windup_time_s", &loops)?,
            current_limit_a: number(currents, "current_limit_a", &loops)?,
        },
        limits,
        d_current_a: number_or(currents, "d_current_a", 0.0, &loops)?,
    })
}

/// The bus capacitor and the six switches' resistances, in phase order.
fn inverter(definition: &J, what: &str) -> Result<InverterParameters, String> {
    let value = object(definition, "inverter", what)?;
    let what = format!("{what}.inverter");
    let keys = [
        "dc_capacitance_f",
        "high_on_resistance_ohm",
        "low_on_resistance_ohm",
    ];
    fields(value, &keys, &what)?;
    Ok(InverterParameters {
        dc_capacitance_f: number(value, keys[0], &what)?,
        high_on_resistance_ohm: numbers(value, keys[1], &what)?,
        low_on_resistance_ohm: numbers(value, keys[2], &what)?,
    })
}

fn motor(definition: &J, what: &str) -> Result<SynchronousMotorParameters, String> {
    let value = object(definition, "motor", what)?;
    let what = format!("{what}.motor");
    let keys = [
        "d_inductance_h",
        "q_inductance_h",
        "winding_resistance_ohm",
        "pm_flux_linkage_wb",
        "rotor_inertia_kg_m2",
        "stator_inertia_kg_m2",
        "bearing_drag_nm_s_per_rad",
        "pole_pairs",
    ];
    fields(value, &keys, &what)?;
    let pole_pairs = value
        .get("pole_pairs")
        .and_then(|count| index_below(count, 1025))
        .and_then(|count| u32::try_from(count).ok())
        .filter(|&count| count > 0)
        .ok_or_else(|| format!("{what}.pole_pairs: a whole number, 1 to 1024"))?;
    Ok(SynchronousMotorParameters {
        d_inductance_h: number(value, keys[0], &what)?,
        q_inductance_h: number(value, keys[1], &what)?,
        winding_resistance_ohm: number(value, keys[2], &what)?,
        pm_flux_linkage_wb: number(value, keys[3], &what)?,
        rotor_inertia_kg_m2: number(value, keys[4], &what)?,
        stator_inertia_kg_m2: number(value, keys[5], &what)?,
        bearing_drag_nm_s_per_rad: number(value, keys[6], &what)?,
        pole_pairs,
    })
}

fn controls(definition: &J, what: &str) -> Result<SolveControls, String> {
    let halvings = number_or(definition, "backtracking_halvings", DEFAULT_HALVINGS, what)?;
    if halvings.fract() != 0.0 || !(0.0..=64.0).contains(&halvings) {
        return Err(format!(
            "{what}.backtracking_halvings: a whole number, 0 to 64"
        ));
    }
    let [absolute, relative] = match definition.get("energy_tolerance") {
        None => DEFAULT_ENERGY_TOLERANCE,
        Some(given) => {
            let what = format!("{what}.energy_tolerance");
            fields(given, &["absolute_j", "relative"], &what)?;
            [
                number(given, "absolute_j", &what)?,
                number(given, "relative", &what)?,
            ]
        }
    };
    Ok(SolveControls {
        solve: match definition.get("solve") {
            None => DEFAULT_SOLVE,
            Some(_) => solve(definition, what)?,
        },
        // Checked above to be a whole number up to 64.
        backtracking_halvings: halvings as u8,
        absolute_energy_tolerance_j: absolute,
        relative_energy_tolerance: relative,
    })
}

/// The start. Both buses take the battery's voltage unless the scene gives
/// one, and the motor stands still without current.
fn start(definition: &J, what: &str) -> Result<SynchronousDriveStart, String> {
    let value = object(definition, "start", what)?;
    let what = format!("{what}.start");
    fields(
        value,
        &[
            "soc",
            "polarization_v",
            "battery_bus_v",
            "inverter_bus_v",
            "current_dq_a",
            "angle_rad",
            "shaft_rad_s",
        ],
        &what,
    )?;
    let pair = |key: &str| match value.get(key) {
        None => Ok([0.0; 2]),
        Some(_) => numbers(value, key, &what),
    };
    let battery_bus_v = number(value, "battery_bus_v", &what)?;
    Ok(SynchronousDriveStart {
        soc: number(value, "soc", &what)?,
        polarization_v: number_or(value, "polarization_v", 0.0, &what)?,
        battery_bus_v,
        inverter_bus_v: number_or(value, "inverter_bus_v", battery_bus_v, &what)?,
        current_dq_a: pair("current_dq_a")?,
        angle_rad: number_or(value, "angle_rad", 0.0, &what)?,
        shaft_rad_s: pair("shaft_rad_s")?,
    })
}

/// The drive now, each loss's last rate (null before the first step) and the
/// totals since the start.
pub(super) fn values(system: &System, node: NodeId, declared: &Declared) -> Vec<(String, f64)> {
    let (reading, parameters, period_s) = match declared {
        Declared::Speed(drive) => (
            system
                .state::<SynchronousDriveState>(node)
                .and_then(|state| drive.read(state).ok()),
            drive.parameters(),
            drive.sample_period_s(),
        ),
        Declared::Torque(drive) => (
            system
                .state::<SynchronousTorqueDriveState>(node)
                .and_then(|state| drive.read(state).ok()),
            drive.parameters(),
            drive.sample_period_s(),
        ),
    };
    let Some(r) = reading else {
        return Vec::new();
    };
    // Exact below 2^53 samples.
    #[allow(clippy::cast_precision_loss)]
    let count = |samples: u64| samples as f64;
    let mut values: Vec<(String, f64)> = [
        ("rotor_rad_s", r.shaft_rad_s[0]),
        ("stator_rad_s", r.shaft_rad_s[1]),
        ("relative_rad_s", r.shaft_rad_s[0] - r.shaft_rad_s[1]),
        ("angle_rad", r.angle_rad),
        ("motor_torque_n_m", r.electromagnetic_torque_nm),
        ("torque_command_n_m", r.torque_command_nm),
        ("d_current_a", r.current_dq_a[0]),
        ("q_current_a", r.current_dq_a[1]),
        ("phase_a_current_a", r.phase_current_a[0]),
        ("phase_b_current_a", r.phase_current_a[1]),
        ("phase_c_current_a", r.phase_current_a[2]),
        ("duty_a", r.duty[0]),
        ("duty_b", r.duty[1]),
        ("duty_c", r.duty[2]),
        ("soc", r.soc),
        ("polarization_v", r.polarization_v),
        ("battery_bus_v", r.battery_bus_v),
        ("inverter_bus_v", r.inverter_bus_v),
        ("lead_current_a", r.lead_current_a),
        ("samples", count(r.samples)),
        ("current_limited_samples", count(r.current_limited_samples)),
        ("power_limited_samples", count(r.power_limited_samples)),
        ("voltage_limited_samples", count(r.voltage_limited_samples)),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect();
    for (port, total_j) in HEAT_PORTS.into_iter().zip(r.heat_j) {
        let rate_w = system
            .port(node, port)
            .filter(|_| system.steps() > 0)
            .map_or(f64::NAN, |port| -system.last_output(port)[0]);
        values.push((format!("{port}_w"), rate_w));
        values.push((format!("{port}_j"), total_j));
    }
    let [rotor_j, stator_j] = r.shaft_work_j;
    let heat_j: f64 = r.heat_j.iter().sum();
    values.extend(
        [
            // What the shafts passed on to their loads.
            ("rotor_work_out_j", -rotor_j),
            ("stator_work_out_j", -stator_j),
            ("heat_j", heat_j),
            // The first law of the drive: its stores gave the rest.
            ("drawn_from_storage_j", heat_j - rotor_j - stator_j),
            ("current_limit_a", parameters.current.current_limit_a),
            ("sample_period_s", period_s),
        ]
        .map(|(key, value)| (key.to_owned(), value)),
    );
    values
}

/// A few sentences per drive: what it does now and where its energy went.
pub(super) fn text_report(values: &[(&str, Vec<(String, f64)>)]) -> String {
    let mut out = String::new();
    for (name, values) in values {
        let at = |key: &str| {
            values
                .iter()
                .find(|(known, _)| known == key)
                .map_or(f64::NAN, |(_, value)| *value)
        };
        let rpm = |rad_s: f64| rad_s * 60.0 / std::f64::consts::TAU;
        let _ = writeln!(
            out,
            "\nMotor drive {name}:\n  rotor at {:.1} rpm against the stator, motor torque {:.4} N m, \
             winding current {:.3} A of {:.3} A allowed, battery at {:.2} % and {:.3} V",
            rpm(at("relative_rad_s")),
            at("motor_torque_n_m"),
            at("d_current_a").hypot(at("q_current_a")),
            at("current_limit_a"),
            100.0 * at("soc"),
            at("battery_bus_v"),
        );
        let _ = writeln!(
            out,
            "  since the start its battery, capacitors, windings and rotors gave up {:.4} J: \
             {:.4} J went out through the shafts and {:.4} J became heat",
            at("drawn_from_storage_j"),
            at("rotor_work_out_j") + at("stator_work_out_j"),
            at("heat_j"),
        );
        let mut losses: Vec<(&str, f64)> = LOSSES
            .into_iter()
            .enumerate()
            .map(|(index, loss)| {
                // The last name covers the six switch channels.
                let ports = if index == 5 { 5..11 } else { index..index + 1 };
                let total = HEAT_PORTS[ports]
                    .iter()
                    .map(|port| at(&format!("{port}_j")))
                    .sum();
                (loss, total)
            })
            .collect();
        losses.sort_by(|a, b| b.1.total_cmp(&a.1));
        let losses: Vec<_> = losses
            .iter()
            .map(|(loss, joules)| format!("{loss} {joules:.4} J"))
            .collect();
        let _ = writeln!(out, "  heat: {}", losses.join(", "));
        let limited = [
            ("current", at("current_limited_samples")),
            ("shaft power or torque", at("power_limited_samples")),
            ("bus voltage", at("voltage_limited_samples")),
        ];
        for (limit, samples) in limited.into_iter().filter(|(_, samples)| *samples > 0.0) {
            let _ = writeln!(
                out,
                "  its {limit} limit held it back in {samples:.0} of {:.0} control periods",
                at("samples")
            );
        }
    }
    out
}

/// What the report must not be read as saying.
pub(super) const NO_CLAIM: &str = "a synchronous_drive keeps every resistance at its authored \
     value at any temperature; its inverter is averaged over a switching period, so there is no \
     ripple, switching loss, dead time or device limit; its magnetics are linear, without \
     saturation, iron loss or cogging; its controllers read the exact speed, angle and current; \
     nothing here shows that its gains are stable on a real machine";
