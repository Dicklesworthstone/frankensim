//! `wound_field_machine`: fs-em's [`WoundFieldMachineComponent`], fs-phs's
//! six-state wound-field synchronous machine, as one element with its
//! stator's alpha and beta windings, its rotor's field winding, both shafts
//! and one heat port.
//!
//! The scene authors the machine's constants and its start. What drives the
//! windings and what the shafts turn are the scene's too: prescribe a voltage
//! on `stator_alpha`, `stator_beta` and `field` (two sines at the supply's
//! frequency a quarter period apart turn the stator's field), or join them to
//! circuits; join `rotor` and `stator` to loads, inertias, mounts or gears.

use std::fmt::Write as _;

use fs_em::machines::wound_field::{
    WoundFieldComponentState, WoundFieldMachineComponent, WoundFieldParameters,
};
use fs_ports::component::{Component as _, PortSpec};
use fs_system::battery::SolveBudget;
use fs_system::{NodeId, System, SystemBuilder};

use super::battery::{halvings, solve};
use super::motor_drive::{numbers, object};
use super::{J, Refusal, fields, index_below, number, number_or};

/// fs-em's test values for this machine, used when the scene gives none: the
/// Newton limits of a step and the halvings of an update.
const DEFAULT_SOLVE: SolveBudget = SolveBudget {
    relative: 1e-11,
    absolute: 1e-12,
    max_iterations: 40,
};
const DEFAULT_HALVINGS: u8 = 8;

const FIELDS: [&str; 14] = [
    "kind",
    "d_inductance_h",
    "q_inductance_h",
    "field_inductance_h",
    "mutual_inductance_h",
    "winding_resistance_ohm",
    "field_resistance_ohm",
    "pole_pairs",
    "rotor_inertia_kg_m2",
    "stator_inertia_kg_m2",
    "bearing_drag_nm_s_per_rad",
    "start",
    "solve",
    "backtracking_halvings",
];
const START: [&str; 4] = [
    "current_dq_a",
    "field_current_a",
    "angle_rad",
    "shaft_rad_s",
];

/// The machine again, to read its state with its owner's laws.
pub(super) struct Declared {
    machine: WoundFieldMachineComponent,
}

/// A `wound_field_machine` added to `builder` as `name` at its start.
pub(super) fn add(
    builder: &mut SystemBuilder,
    name: &str,
    definition: &J,
    what: &str,
) -> Result<(NodeId, Vec<PortSpec>, Declared), Refusal> {
    fields(definition, &FIELDS, what)?;
    let parameters = parameters(definition, what)?;
    let budget = match definition.get("solve") {
        None => DEFAULT_SOLVE,
        Some(_) => solve(definition, what)?,
    };
    let halvings = match definition.get("backtracking_halvings") {
        None => DEFAULT_HALVINGS,
        Some(_) => halvings(definition, what)?,
    };
    let build = || {
        WoundFieldMachineComponent::new(parameters, budget, halvings)
            .map_err(|error| format!("{what}: {error}"))
    };
    let machine = build()?;
    let state = start(&machine, definition, what)?;
    let ports = machine.ports().to_vec();
    let declared = Declared { machine: build()? };
    let node = builder
        .add(name, machine, state)
        .map_err(|error| Refusal::Admission(error.to_string()))?;
    Ok((node, ports, declared))
}

/// The machine's constants. fs-phs refuses inductances that store no energy
/// or a field coupling of `mutual_inductance_h^2 >= d_inductance_h *
/// field_inductance_h`, which would store negative energy.
fn parameters(definition: &J, what: &str) -> Result<WoundFieldParameters, String> {
    let pole_pairs = definition
        .get("pole_pairs")
        .and_then(|count| index_below(count, 1025))
        .and_then(|count| u32::try_from(count).ok())
        .filter(|&count| count > 0)
        .ok_or_else(|| format!("{what}.pole_pairs: a whole number, 1 to 1024"))?;
    let at = |key: &str| number(definition, key, what);
    Ok(WoundFieldParameters {
        d_inductance_h: at("d_inductance_h")?,
        q_inductance_h: at("q_inductance_h")?,
        field_inductance_h: at("field_inductance_h")?,
        mutual_df_inductance_h: at("mutual_inductance_h")?,
        stator_resistance_ohm: at("winding_resistance_ohm")?,
        field_resistance_ohm: at("field_resistance_ohm")?,
        pole_pairs,
        rotor_inertia_kg_m2: at("rotor_inertia_kg_m2")?,
        stator_inertia_kg_m2: at("stator_inertia_kg_m2")?,
        bearing_drag_nm_s_per_rad: at("bearing_drag_nm_s_per_rad")?,
    })
}

/// The start: stator currents in the rotor's d and q axes, the field current,
/// the rotor's angle against the stator and both shafts' speeds. Each one the
/// scene omits is zero.
fn start(
    machine: &WoundFieldMachineComponent,
    definition: &J,
    element: &str,
) -> Result<WoundFieldComponentState, String> {
    let what = format!("{element}.start");
    let (current_dq_a, field_current_a, angle_rad, shaft_rad_s) = match definition.get("start") {
        None => ([0.0; 2], 0.0, 0.0, [0.0; 2]),
        Some(_) => {
            let value = object(definition, "start", element)?;
            fields(value, &START, &what)?;
            let pair = |key: &str| -> Result<[f64; 2], String> {
                match value.get(key) {
                    None => Ok([0.0; 2]),
                    Some(_) => numbers(value, key, &what),
                }
            };
            (
                pair("current_dq_a")?,
                number_or(value, "field_current_a", 0.0, &what)?,
                number_or(value, "angle_rad", 0.0, &what)?,
                pair("shaft_rad_s")?,
            )
        }
    };
    machine
        .initial_state(current_dq_a, field_current_a, angle_rad, shaft_rad_s)
        .map_err(|error| format!("{what}: {error}"))
}

/// The machine now, read from its state, and what crossed each of its ports
/// in the last step (null before the first).
pub(super) fn values(system: &System, node: NodeId, declared: &Declared) -> Vec<(String, f64)> {
    let Some(state) = system.state::<WoundFieldComponentState>(node) else {
        return Vec::new();
    };
    let Ok(point) = declared.machine.operating_point(state) else {
        return Vec::new();
    };
    // What the port was given and what the machine gave back over the last
    // step: voltage and current for a winding, torque and speed for a shaft,
    // the sink's temperature and the heat into the machine for `heat`. Their
    // product is the power into the machine, the same as in its receipt.
    let port = |name: &str| {
        system
            .port(node, name)
            .filter(|_| system.steps() > 0)
            .map_or([f64::NAN; 2], |port| {
                [system.last_input(port)[0], system.last_output(port)[0]]
            })
    };
    let [alpha_v, alpha_a] = port("stator_alpha");
    let [beta_v, beta_a] = port("stator_beta");
    let [field_v, field_a] = port("field");
    let [rotor_nm, rotor_port_rad_s] = port("rotor");
    let [stator_nm, stator_port_rad_s] = port("stator");
    let [_, heat_in_w] = port("heat");
    let [rotor_rad_s, stator_rad_s] = point.shaft_speed_rad_s;
    [
        ("rotor_rad_s", rotor_rad_s),
        ("stator_rad_s", stator_rad_s),
        ("relative_rad_s", rotor_rad_s - stator_rad_s),
        ("angle_rad", state.phs[3]),
        ("motor_torque_n_m", point.electromagnetic_torque_nm),
        ("d_current_a", point.current_dq_a[0]),
        ("q_current_a", point.current_dq_a[1]),
        ("alpha_current_a", point.current_alpha_beta_a[0]),
        ("beta_current_a", point.current_alpha_beta_a[1]),
        ("phase_a_current_a", point.phase_current_a[0]),
        ("phase_b_current_a", point.phase_current_a[1]),
        ("phase_c_current_a", point.phase_current_a[2]),
        ("field_current_a", point.field_current_a),
        ("d_flux_wb", point.flux_dq_wb[0]),
        ("q_flux_wb", point.flux_dq_wb[1]),
        ("field_flux_wb", point.field_flux_wb),
        ("field_excitation_flux_wb", point.field_excitation_flux_wb),
        ("stator_alpha_v", alpha_v),
        ("stator_beta_v", beta_v),
        ("field_v", field_v),
        (
            "electrical_power_w",
            alpha_v * alpha_a + beta_v * beta_a + field_v * field_a,
        ),
        (
            "shaft_power_out_w",
            -(rotor_nm * rotor_port_rad_s + stator_nm * stator_port_rad_s),
        ),
        ("heat_w", -heat_in_w),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect()
}

/// A few sentences per machine: how it turns and where the last step's power
/// went.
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
            "\nWound-field machine {name}:\n  rotor at {:.1} rpm against the stator, torque {:.4} N m \
             on the rotor, stator current {:.3} A (d {:.3} A, q {:.3} A), field current {:.3} A",
            rpm(at("relative_rad_s")),
            at("motor_torque_n_m"),
            at("d_current_a").hypot(at("q_current_a")),
            at("d_current_a"),
            at("q_current_a"),
            at("field_current_a"),
        );
        let _ = writeln!(
            out,
            "  in the last step {:.4} W came in through the windings, {:.4} W went out through the \
             shafts and {:.4} W became heat",
            at("electrical_power_w"),
            at("shaft_power_out_w"),
            at("heat_w"),
        );
    }
    out
}

/// What the report must not be read as saying.
pub(super) const NO_CLAIM: &str = "a wound_field_machine keeps its inductances constant, so it has \
     no saturation, slotting, cogging or iron loss; it has no damper winding, so it does not start \
     by itself from rest on a supply of fixed frequency; its windings keep their authored \
     resistance at any temperature; its stator voltages and currents are power-invariant alpha \
     and beta components, not phase values";
