//! `robust_controller`: an H-infinity controller that fs-control designs from
//! a linear plant model and mixed-sensitivity weights that the scene authors,
//! run as its sampled [`SampledHinfController`] with the ports `reference`,
//! `measurement`, `feedforward` and `control`.
//!
//! The design ([`synthesize_hinf`]) is the central two-Riccati controller
//! (Doyle, Glover, Khargonekar and Francis 1989) for the plant weighted for
//! tracking, `W1(s) = bandwidth / (s + bandwidth * steady_state_error_floor)`,
//! for control effort, `control_weight`, and for a multiplicative model error
//! that grows from `low_freq_uncertainty` to `high_freq_uncertainty` about
//! `uncertainty_crossover_rad_s`, with `sensor_noise_weight` on the
//! measurement. fs-control bisects on the bound gamma, keeping a bound only
//! when both Riccati equations solve, their coupling condition holds and the
//! design loop is stable, then measures the weighted loop's peak gain on a
//! frequency grid of its own and refuses a peak above the bound; with one control and one
//! measurement it also finds the gain and phase margins of the loop. The
//! controller is held over each sample by the bilinear (Tustin) map, which
//! keeps its gain at zero frequency.

use std::fmt::Write as _;

use fs_control::component::{SampledHinfController, SampledHinfState};
use fs_control::hinf::{
    HinfConfig, LoopMargins, MixedSensitivityWeights, compute_siso_loop_margins, synthesize_hinf,
};
use fs_control::linearize::{DenseMat, LinearModel};
use fs_ports::component::{Component as _, PortSpec};
use fs_system::{NodeId, System, SystemBuilder};

use super::predictive_controller::input_limits;
use super::{J, Refusal, coefficient_matrix, fields, number, positive, signal_shape};

const FIELDS: [&str; 14] = [
    "kind",
    "sample_period_s",
    "a",
    "b",
    "c",
    "bandwidth_rad_s",
    "steady_state_error_floor",
    "control_weight",
    "low_freq_uncertainty",
    "high_freq_uncertainty",
    "uncertainty_crossover_rad_s",
    "sensor_noise_weight",
    "gamma_max",
    "input_limits",
];

/// The design solves Riccati equations of the plant's states plus two weight
/// states per channel; these keep one element small enough to synthesize at
/// admission.
const MAX_STATES: usize = 16;
const MAX_CHANNELS: usize = 4;
/// Frequencies at which fs-control looks for the loop's crossovers, from
/// 1e-3 to 1e5 rad/s.
const MARGIN_GRID: usize = 400;

/// What the design certified, for the report: the element's state holds only
/// the running controller.
pub(super) struct Declared {
    gamma_bound: f64,
    achieved_norm: f64,
    peak_frequency_rad_s: f64,
    model_error_bound: f64,
    gamma_evaluations: usize,
    margins: Option<LoopMargins>,
}

/// A `robust_controller` added to `builder` as `name`, holding no control
/// (zero, or the limit nearest it) until its first sample at t = 0.
pub(super) fn add(
    builder: &mut SystemBuilder,
    name: &str,
    definition: &J,
    what: &str,
) -> Result<(NodeId, Vec<PortSpec>, Declared), Refusal> {
    fields(definition, &FIELDS, what)?;
    let (states, inputs) = signal_shape(definition, "b", what)?;
    if states > MAX_STATES || inputs > MAX_CHANNELS {
        return Err(format!(
            "{what}.b: at most {MAX_STATES} states (rows) and {MAX_CHANNELS} inputs (columns)"
        )
        .into());
    }
    let (outputs, columns) = signal_shape(definition, "c", what)?;
    if outputs != inputs || columns != states {
        return Err(format!(
            "{what}.c: one measurement per input, {inputs} rows of {states} columns (the design \
             needs as many measurements as controls)"
        )
        .into());
    }
    let matrix = |key: &str, rows: usize, columns: usize| -> Result<DenseMat, String> {
        let what = format!("{what}.{key}");
        let entries = coefficient_matrix(definition.get(key), rows, columns, &what)?;
        DenseMat::from_row_major(rows, columns, entries).map_err(|error| format!("{what}: {error}"))
    };
    let refused = |error: fs_control::ControlError| format!("{what}: {error}");
    let plant = LinearModel {
        a: matrix("a", states, states)?,
        b: matrix("b", states, inputs)?,
        c: matrix("c", outputs, states)?,
        // The design needs a strictly proper plant.
        d: DenseMat::zeros(outputs, inputs),
        x_eq: vec![0.0; states],
        u_eq: vec![0.0; inputs],
        y_eq: vec![0.0; outputs],
        dt_s: None,
        equilibrium_residual: 0.0,
    };
    let weights = weights(definition, what)?;
    let mut config = HinfConfig::default();
    if definition.get("gamma_max").is_some() {
        config.gamma_max = positive(definition, "gamma_max", what)?;
        if config.gamma_max <= config.gamma_min {
            return Err(format!("{what}.gamma_max: above {}", config.gamma_min).into());
        }
    }
    let report = weights
        .build_generalized_plant(&plant)
        .and_then(|generalized| synthesize_hinf(&generalized, config))
        .map_err(refused)?;
    let margins = if inputs == 1 {
        Some(compute_siso_loop_margins(&plant, &report.controller, MARGIN_GRID).map_err(refused)?)
    } else {
        None
    };
    let controller = SampledHinfController::from_synthesis(
        &report,
        margins,
        positive(definition, "sample_period_s", what)?,
        input_limits(definition, inputs, what)?,
    )
    .map_err(refused)?;
    let state = controller.initial_state();
    let ports = controller.ports().to_vec();
    // With its tangent, the coupled step can solve a loop the controller closes.
    let node = builder
        .add_with_tangent(name, controller, state)
        .map_err(|error| Refusal::Admission(error.to_string()))?;
    let declared = Declared {
        gamma_bound: report.gamma_bound,
        achieved_norm: report.achieved_hinf_norm,
        peak_frequency_rad_s: report.peak_frequency_rad_s,
        model_error_bound: report.guaranteed_model_error_bound,
        gamma_evaluations: report.gamma_evaluations,
        margins,
    };
    Ok((node, ports, declared))
}

/// The seven weights, each refused by name when it is out of its range
/// (fs-control refuses them only as a set).
fn weights(definition: &J, what: &str) -> Result<MixedSensitivityWeights, String> {
    let floor = number(definition, "steady_state_error_floor", what)?;
    if !(floor > 0.0 && floor < 1.0) {
        return Err(format!(
            "{what}: steady_state_error_floor must be above 0 and below 1"
        ));
    }
    let low = number(definition, "low_freq_uncertainty", what)?;
    if !(low.is_finite() && low >= 0.0) {
        return Err(format!(
            "{what}: low_freq_uncertainty must be finite and not negative"
        ));
    }
    let high = number(definition, "high_freq_uncertainty", what)?;
    if !(high.is_finite() && high > low) {
        return Err(format!(
            "{what}: high_freq_uncertainty must be finite and above low_freq_uncertainty"
        ));
    }
    Ok(MixedSensitivityWeights {
        bandwidth_rad_s: positive(definition, "bandwidth_rad_s", what)?,
        steady_state_error_floor: floor,
        control_weight: positive(definition, "control_weight", what)?,
        low_freq_uncertainty: low,
        high_freq_uncertainty: high,
        uncertainty_crossover_rad_s: positive(definition, "uncertainty_crossover_rad_s", what)?,
        sensor_noise_weight: positive(definition, "sensor_noise_weight", what)?,
    })
}

/// The held control and what the design certified: its bound gamma, the
/// peak gain measured on its own grid and where, the model error the bound
/// covers, and, with one channel, the margins and crossovers that exist.
pub(super) fn values(system: &System, node: NodeId, declared: &Declared) -> Vec<(String, f64)> {
    let Some(state) = system.state::<SampledHinfState>(node) else {
        return Vec::new();
    };
    // Exact below 2^53.
    #[allow(clippy::cast_precision_loss)]
    let count = |count: u64| count as f64;
    // A count of trial bounds: the doublings up to gamma_max, then at most
    // 32 bisection steps and the backed-off bound.
    #[allow(clippy::cast_precision_loss)]
    let evaluations = declared.gamma_evaluations as f64;
    let mut values: Vec<(String, f64)> = state
        .held_control()
        .iter()
        .enumerate()
        .map(|(index, &control)| (format!("control{index}"), control))
        .collect();
    let mut certified = vec![
        ("samples", count(state.samples())),
        ("limited_samples", count(state.saturated_samples())),
        ("gamma_bound", declared.gamma_bound),
        ("achieved_norm", declared.achieved_norm),
        ("peak_frequency_rad_s", declared.peak_frequency_rad_s),
        ("model_error_bound", declared.model_error_bound),
        ("gamma_evaluations", evaluations),
    ];
    if let Some(margins) = declared.margins {
        // An infinite margin is the absence of its crossover, which the
        // report says in words.
        certified.extend(
            [
                ("gain_margin_db", Some(margins.gain_margin_db)),
                ("phase_crossover_rad_s", margins.phase_crossover_rad_s),
                ("phase_margin_deg", Some(margins.phase_margin_deg)),
                ("gain_crossover_rad_s", margins.gain_crossover_rad_s),
            ]
            .into_iter()
            .filter_map(|(key, value)| Some((key, value.filter(|known| known.is_finite())?))),
        );
    }
    values.extend(
        certified
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value)),
    );
    values
}

/// A few sentences per controller: what its design certified, its margins,
/// and how often a limit held its output.
pub(super) fn text_report(values: &[(&str, Vec<(String, f64)>)]) -> String {
    let mut out = String::new();
    for (name, values) in values {
        let at = |key: &str| {
            values
                .iter()
                .find(|(known, _)| known == key)
                .map(|(_, value)| *value)
        };
        let value = |key: &str| at(key).unwrap_or(f64::NAN);
        let _ = writeln!(
            out,
            "\nRobust controller {name}:\n  its design keeps the weighted loop's gain under {:.4} \
             (measured {:.4} at {:.3} rad/s); by the small-gain theorem that loop stays stable for \
             any stable model error up to {:.4} of its weighted scale",
            value("gamma_bound"),
            value("achieved_norm"),
            value("peak_frequency_rad_s"),
            value("model_error_bound"),
        );
        let gain = match (at("gain_margin_db"), at("phase_crossover_rad_s")) {
            (Some(margin), Some(crossover)) => Some(format!(
                "gain margin {margin:.1} dB at {crossover:.1} rad/s"
            )),
            _ => None,
        };
        let phase = match (at("phase_margin_deg"), at("gain_crossover_rad_s")) {
            (Some(margin), Some(crossover)) => Some(format!(
                "phase margin {margin:.1} degrees at {crossover:.1} rad/s"
            )),
            _ => None,
        };
        // Margins exist for one channel only; a loop with neither crossover
        // has nothing to say here.
        if gain.is_some() || phase.is_some() {
            let gain =
                gain.unwrap_or_else(|| "no phase crossover, so no finite gain margin".to_owned());
            let phase = phase.unwrap_or_else(|| "the loop gain never crosses 1".to_owned());
            let _ = writeln!(out, "  of its design loop: {gain}; {phase}");
        }
        let _ = writeln!(
            out,
            "  in {:.0} samples a limit held its output in {:.0}",
            value("samples"),
            value("limited_samples"),
        );
    }
    out
}

/// What the report must not be read as saying.
pub(super) const NO_CLAIM: &str = "a robust_controller's bound and margins are those of its \
     design, the continuous-time loop with the linear plant model that the scene authors: they do \
     not cover the sampled loop, its input limits or the plant that it drives, and the controller \
     has no anti-windup, so a limit that holds its output can let its states run on";
