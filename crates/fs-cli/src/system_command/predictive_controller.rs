//! `predictive_controller`: fs-control's [`SampledMpcController`], a
//! receding-horizon planner on a linear model that the scene authors, as one
//! signal element with the ports `state`, `state_ref`, `input_ref` and
//! `control`.
//!
//! The scene gives the model in continuous time, `dx/dt = a x + b u`, and
//! fs-control holds it exactly over each sample period (a zero-order hold).
//! At each sample the element reads the state and both references, solves the
//! horizon's quadratic program within a fixed number of iterations and holds
//! the first move until the next sample. Without a `terminal_cost` the horizon
//! ends on the discrete Riccati solution of the model, so while no limit is
//! active the move is the linear-quadratic regulator's.

use std::fmt::Write as _;

use fs_control::component::{SampledMpcController, SampledMpcState};
use fs_control::linearize::{DenseMat, LinearModel};
use fs_control::mpc::{MpcConfig, MpcController, StateConstraint};
use fs_ports::component::{Component as _, PortSpec};
use fs_system::{NodeId, System, SystemBuilder};

use super::{J, Refusal, coefficient_matrix, fields, index_below, number, positive, signal_shape};

const FIELDS: [&str; 13] = [
    "kind",
    "sample_period_s",
    "a",
    "b",
    "state_cost",
    "input_cost",
    "terminal_cost",
    "horizon",
    "input_limits",
    "state_limits",
    "qp_iterations",
    "qp_tolerance",
    "refuse_infeasible",
];

/// The planner's size: its quadratic program has `horizon * inputs` unknowns
/// and a dense Hessian, so these keep one element small enough to factor.
const MAX_STATES: usize = 16;
const MAX_INPUTS: usize = 8;
const MAX_HORIZON: usize = 200;
const MAX_MOVES: usize = 400;
const MAX_QP_ITERATIONS: usize = 100_000;
const DEFAULT_QP_ITERATIONS: usize = 200;
const DEFAULT_QP_TOLERANCE: f64 = 1e-9;

/// fs-control names each state limit with a static label; the scene's limits
/// are told apart by their order.
const LIMIT_LABELS: [&str; 8] = [
    "state_limits[0]",
    "state_limits[1]",
    "state_limits[2]",
    "state_limits[3]",
    "state_limits[4]",
    "state_limits[5]",
    "state_limits[6]",
    "state_limits[7]",
];

/// What the report needs beyond the element's state.
pub(super) struct Declared {
    qp_iterations: usize,
}

/// A `predictive_controller` added to `builder` as `name`, holding no move
/// (zero) until its first sample at t = 0.
pub(super) fn add(
    builder: &mut SystemBuilder,
    name: &str,
    definition: &J,
    what: &str,
) -> Result<(NodeId, Vec<PortSpec>, Declared), Refusal> {
    fields(definition, &FIELDS, what)?;
    let (states, inputs) = signal_shape(definition, "b", what)?;
    if states > MAX_STATES || inputs > MAX_INPUTS {
        return Err(format!(
            "{what}.b: at most {MAX_STATES} states (rows) and {MAX_INPUTS} inputs (columns)"
        )
        .into());
    }
    let matrix = |key: &str, rows: usize, columns: usize| -> Result<DenseMat, String> {
        let what = format!("{what}.{key}");
        let entries = coefficient_matrix(definition.get(key), rows, columns, &what)?;
        DenseMat::from_row_major(rows, columns, entries).map_err(|error| format!("{what}: {error}"))
    };
    let cost = |key: &str, size: usize| -> Result<DenseMat, String> {
        let cost = matrix(key, size, size)?;
        symmetric(&cost, &format!("{what}.{key}"))?;
        Ok(cost)
    };
    let refused = |error: fs_control::ControlError| format!("{what}: {error}");
    let period = positive(definition, "sample_period_s", what)?;
    let model = LinearModel {
        a: matrix("a", states, states)?,
        b: matrix("b", states, inputs)?,
        // The planner reads the whole state.
        c: DenseMat::eye(states),
        d: DenseMat::zeros(states, inputs),
        x_eq: vec![0.0; states],
        u_eq: vec![0.0; inputs],
        y_eq: vec![0.0; states],
        dt_s: None,
        equilibrium_residual: 0.0,
    }
    .discretize_zoh(period)
    .map_err(refused)?;
    let horizon = definition
        .get("horizon")
        .and_then(|value| index_below(value, MAX_HORIZON + 1))
        .filter(|&horizon| horizon > 0 && horizon * inputs <= MAX_MOVES)
        .ok_or_else(|| {
            format!(
                "{what}.horizon: a whole number of samples, 1 to {MAX_HORIZON}, at most \
                 {MAX_MOVES} moves in all (horizon times inputs)"
            )
        })?;
    let qp_iterations = match definition.get("qp_iterations") {
        None => DEFAULT_QP_ITERATIONS,
        Some(value) => index_below(value, MAX_QP_ITERATIONS + 1)
            .filter(|&count| count > 0)
            .ok_or_else(|| {
                format!("{what}.qp_iterations: a whole number, 1 to {MAX_QP_ITERATIONS}")
            })?,
    };
    let config = MpcConfig {
        horizon,
        q: cost("state_cost", states)?,
        r: cost("input_cost", inputs)?,
        terminal_p: match definition.get("terminal_cost") {
            None => None,
            Some(_) => Some(cost("terminal_cost", states)?),
        },
        input_bounds: input_limits(definition, inputs, what)?,
        state_constraints: state_limits(definition, states, what)?,
        max_qp_iterations: qp_iterations,
        qp_tolerance: match definition.get("qp_tolerance") {
            None => DEFAULT_QP_TOLERANCE,
            Some(_) => positive(definition, "qp_tolerance", what)?,
        },
    };
    let refuse = match definition.get("refuse_infeasible") {
        None => false,
        Some(J::Bool(refuse)) => *refuse,
        Some(_) => return Err(format!("{what}.refuse_infeasible: expected a boolean").into()),
    };
    let controller = MpcController::new(model, config)
        .and_then(SampledMpcController::new)
        .map_err(refused)?
        .with_refuse_infeasible(refuse);
    let state = controller.initial_state();
    let ports = controller.ports().to_vec();
    // With its tangent (the planner's first move as a function of the state and the references,
    // zero between samples), the coupled step can solve a loop the planner closes, as it solves
    // one a speed controller closes.
    let node = builder
        .add_with_tangent(name, controller, state)
        .map_err(|error| Refusal::Admission(error.to_string()))?;
    Ok((node, ports, Declared { qp_iterations }))
}

/// fs-control reads a cost as a symmetric matrix and checks only its shape.
fn symmetric(cost: &DenseMat, what: &str) -> Result<(), String> {
    let size = cost.rows();
    let scale = (0..size)
        .flat_map(|row| (0..size).map(move |column| (row, column)))
        .map(|(row, column)| cost.get(row, column).abs())
        .fold(0.0, f64::max);
    for row in 0..size {
        for column in row + 1..size {
            let (upper, lower) = (cost.get(row, column), cost.get(column, row));
            if (upper - lower).abs() > 1e-12 * scale {
                return Err(format!(
                    "{what}: must be symmetric; [{row}][{column}] is {upper} and \
                     [{column}][{row}] is {lower}"
                ));
            }
        }
    }
    Ok(())
}

/// Each input's `[low, high]`, `null` for a side without a limit; no limits
/// at all when the scene omits `input_limits`.
pub(super) fn input_limits(
    definition: &J,
    inputs: usize,
    what: &str,
) -> Result<Vec<(f64, f64)>, String> {
    let Some(given) = definition.get("input_limits") else {
        return Ok(vec![(f64::NEG_INFINITY, f64::INFINITY); inputs]);
    };
    let what = format!("{what}.input_limits");
    let rows = given
        .as_array()
        .filter(|rows| rows.len() == inputs)
        .ok_or_else(|| format!("{what}: one [low, high] per input, {inputs} in all"))?;
    rows.iter()
        .enumerate()
        .map(|(index, row)| {
            let what = format!("{what}[{index}]");
            let pair = row
                .as_array()
                .filter(|pair| pair.len() == 2)
                .ok_or_else(|| format!("{what}: expected [low, high]"))?;
            let side = |value: &J, none: f64| match value {
                J::Null => Ok(none),
                value => value
                    .as_f64()
                    .filter(|limit| limit.is_finite())
                    .ok_or_else(|| format!("{what}: each side is a finite number or null")),
            };
            let (low, high) = (
                side(&pair[0], f64::NEG_INFINITY)?,
                side(&pair[1], f64::INFINITY)?,
            );
            if low > high {
                return Err(format!("{what}: low {low} is above high {high}"));
            }
            Ok((low, high))
        })
        .collect()
}

/// Limits on a weighted sum of the predicted states, `lower <= weights . x <=
/// upper`, at every sample of the horizon after the first.
fn state_limits(definition: &J, states: usize, what: &str) -> Result<Vec<StateConstraint>, String> {
    let Some(given) = definition.get("state_limits") else {
        return Ok(Vec::new());
    };
    let what = format!("{what}.state_limits");
    let rows = given
        .as_array()
        .filter(|rows| rows.len() <= LIMIT_LABELS.len())
        .ok_or_else(|| format!("{what}: an array of at most {} limits", LIMIT_LABELS.len()))?;
    rows.iter()
        .zip(LIMIT_LABELS)
        .enumerate()
        .map(|(index, (row, name))| {
            let what = format!("{what}[{index}]");
            fields(row, &["weights", "lower", "upper"], &what)?;
            let weights = row
                .get("weights")
                .and_then(J::as_array)
                .filter(|weights| weights.len() == states)
                .and_then(|weights| {
                    weights
                        .iter()
                        .map(|weight| weight.as_f64().filter(|weight| weight.is_finite()))
                        .collect::<Option<Vec<f64>>>()
                })
                .ok_or_else(|| format!("{what}.weights: {states} finite numbers, one per state"))?;
            let bound = |key: &str, none: f64| match row.get(key) {
                None => Ok(none),
                Some(_) => number(row, key, &what).and_then(|bound| {
                    bound
                        .is_finite()
                        .then_some(bound)
                        .ok_or_else(|| format!("{what}: {key} must be finite"))
                }),
            };
            let (lower, upper) = (
                bound("lower", f64::NEG_INFINITY)?,
                bound("upper", f64::INFINITY)?,
            );
            if row.get("lower").is_none() && row.get("upper").is_none() {
                return Err(format!("{what}: give lower, upper or both"));
            }
            if lower > upper {
                return Err(format!("{what}: lower {lower} is above upper {upper}"));
            }
            Ok(StateConstraint {
                name,
                weights,
                lower,
                upper,
            })
        })
        .collect()
}

/// The held move and what the planner did: its samples, the samples in which
/// a limit bound its plan, those in which no plan kept every limit, its
/// iterations and its bound on the distance of its plan from the exact one.
pub(super) fn values(system: &System, node: NodeId, declared: &Declared) -> Vec<(String, f64)> {
    let Some(state) = system.state::<SampledMpcState>(node) else {
        return Vec::new();
    };
    // Exact below 2^53.
    #[allow(clippy::cast_precision_loss)]
    let count = |count: u64| count as f64;
    // At most MAX_QP_ITERATIONS.
    #[allow(clippy::cast_precision_loss)]
    let budget = declared.qp_iterations as f64;
    let mut values: Vec<(String, f64)> = state
        .held_control()
        .iter()
        .enumerate()
        .map(|(index, &control)| (format!("control{index}"), control))
        .collect();
    values.extend(
        [
            ("samples", count(state.samples())),
            ("limited_samples", count(state.active_constraint_samples())),
            ("infeasible_samples", count(state.infeasible_samples())),
            ("last_violation", state.last_primal_violation()),
            ("max_violation", state.max_primal_violation()),
            ("last_qp_iterations", count(state.last_qp_iterations())),
            ("max_qp_iterations", count(state.max_qp_iterations())),
            ("qp_iteration_budget", budget),
            ("last_error_bound", state.last_optimizer_error_bound()),
            ("max_error_bound", state.max_optimizer_error_bound()),
        ]
        .map(|(key, value)| (key.to_owned(), value)),
    );
    values
}

/// A few sentences per planner: how often a limit shaped its moves, whether
/// any sample had no move that kept every limit, and how hard it worked.
pub(super) fn text_report(values: &[(&str, Vec<(String, f64)>)]) -> String {
    let mut out = String::new();
    for (name, values) in values {
        let at = |key: &str| {
            values
                .iter()
                .find(|(known, _)| known == key)
                .map_or(f64::NAN, |(_, value)| *value)
        };
        let bound = at("max_error_bound");
        // A plan that keeps no limit has no distance from an exact plan.
        let exact = if bound.is_finite() {
            format!(" and was within {bound:.3e} of the exact plan")
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "\nPredictive controller {name}:\n  in {:.0} samples a limit shaped the plan in {:.0}; \
             each plan took at most {:.0} of its {:.0} iterations{exact}",
            at("samples"),
            at("limited_samples"),
            at("max_qp_iterations"),
            at("qp_iteration_budget"),
        );
        if at("infeasible_samples") > 0.0 {
            let _ = writeln!(
                out,
                "  in {:.0} samples no plan kept every limit; the largest planned violation was {:.4}",
                at("infeasible_samples"),
                at("max_violation"),
            );
        }
    }
    out
}

/// What the report must not be read as saying.
pub(super) const NO_CLAIM: &str = "a predictive_controller plans on the linear model that the \
     scene authors, not on the plant that it drives: its limits hold in its own prediction, the \
     plant may still cross them, and the violations reported are the planner's own; nothing here \
     shows that the loop is stable for the plant";
