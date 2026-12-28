//! The `grid_forming_inverter` and `grid_following_inverter` elements and the
//! `island` block of `frankensim acnet` (FE bead B-W2-PV.2).
//!
//! A grid-forming inverter holds the voltages of an island. The verb solves
//! the island and compares the largest line current with the figure that lasts
//! as long as the block's `duration_s` ([`fs_acnet::solve_island`]). A demand
//! above it is refused with the typed `source_current_limit_exceeded`, and one
//! above the power of the DC side with `source_power_exceeded`; neither gives
//! a voltage. A grid-following inverter is a current-limited source, and the
//! receipt's `grid_following_inverters` say what limits it.
//!
//! The DC side's power is stated, or is the largest power of a photovoltaic
//! array at stated conditions, from the card the `pv-array` verb takes.

use fs_acnet::{
    AcNetError, CurrentLimit, DcSupply, Element, GridFollowingInverter, GridFormingInverter,
    InverterSystem, IslandControls, IslandSolution, NetworkReport, NetworkSpec, NonlinearControls,
    PARALLEL_WITHOUT_DROOP, ShaftLoadControls, SurgeFigure,
};

use super::nonlinear::{self, number};
use super::prepare::Refusal;
use super::{
    Failure, bad, complex, complex_field, coupled, field, in_cx, num, object, opt, quote, refused,
    shaft, solve_failure, string, strings,
};
use crate::json_read::JsonValue as J;
use crate::pv_array;

/// The request blocks that read the network at another state than the one the
/// inverters are solved in.
const ANOTHER_STATE: [&str; 13] = [
    "thevenin",
    "faults",
    "xr",
    "peak_multimode",
    "fault_preparation",
    "islands",
    "stall",
    "steady_states",
    "continuation",
    "regulation",
    "voltage_hold",
    "load_share",
    "harmonics",
];

/// An inverter's DC side and, where an array is behind it, the array's card.
#[derive(Clone)]
struct Dc {
    supply: DcSupply,
    card: Option<[String; 3]>,
}

/// The request's inverters.
#[derive(Default)]
pub(super) struct Inverters {
    forming: Option<(GridFormingInverter, Option<Dc>)>,
    following: Vec<Following>,
}

/// A grid-following inverter of the request.
pub(super) struct Following {
    inverter: GridFollowingInverter,
    dc: Option<Dc>,
}

/// A grid-forming inverter and the island it is asked to carry.
pub(super) struct Island {
    inverter: GridFormingInverter,
    dc: Option<Dc>,
    controls: IslandControls,
}

fn parse_dc(value: &J, path: &str) -> Result<Option<Dc>, Failure> {
    let Some(dc) = value.get("dc") else {
        return Ok(None);
    };
    let path = format!("{path}.dc");
    object(dc, &["efficiency", "available_w", "array"], &path)?;
    let (available_w, card) = match (dc.get("available_w"), dc.get("array")) {
        (Some(_), None) => (number(dc, "available_w", &path)?, None),
        (None, array @ Some(_)) => {
            let (power, card) =
                pv_array::group_power(array, &format!("{path}.array")).map_err(|f| Failure {
                    exit_code: f.exit_code,
                    code: f.code.into(),
                    message: f.message,
                })?;
            (power, Some(card))
        }
        _ => {
            return Err(bad(format!(
                "{path} needs exactly one of available_w and array"
            )));
        }
    };
    Ok(Some(Dc {
        supply: DcSupply {
            available_w,
            efficiency: number(dc, "efficiency", &path)?,
        },
        card,
    }))
}

/// `elements[index]` of kind `grid_forming_inverter`, as the elements the
/// network holds.
pub(super) fn parse_forming(
    value: &J,
    index: usize,
    inverters: &mut Inverters,
) -> Result<Vec<Element>, coupled::Rejected> {
    let path = format!("elements[{index}]");
    let keys = [
        "id",
        "kind",
        "system",
        "lines",
        "neutral",
        "line_to_neutral_v",
        "continuous_a",
        "surge",
        "dc",
    ];
    object(value, &keys, &path)?;
    if inverters.forming.is_some() {
        return Err(refused(
            "acnet.unsupported_configuration",
            format!(
                "{path}: unsupported_configuration({PARALLEL_WITHOUT_DROOP}): a second grid_forming_inverter, which states no droop"
            ),
        )
        .into());
    }
    let system = match string(value, "system", &path)?.as_str() {
        "single_phase_2wire" => InverterSystem::SinglePhase,
        "split_phase_3wire" => InverterSystem::SplitPhase,
        "wye_4wire" => InverterSystem::Wye,
        other => {
            return Err(bad(format!(
                "{path}.system {other:?} is not single_phase_2wire, split_phase_3wire or wye_4wire"
            ))
            .into());
        }
    };
    let surge = field(value, "surge", &path)?
        .as_array()
        .ok_or_else(|| {
            bad(format!(
                "{path}.surge must be a list, empty without figures"
            ))
        })?
        .iter()
        .enumerate()
        .map(|(k, figure)| {
            let path = format!("{path}.surge[{k}]");
            object(figure, &["current_a", "duration_s"], &path)?;
            Ok(SurgeFigure {
                current_a: number(figure, "current_a", &path)?,
                duration_s: number(figure, "duration_s", &path)?,
            })
        })
        .collect::<Result<_, Failure>>()?;
    let dc = parse_dc(value, &path)?;
    let inverter = GridFormingInverter {
        id: string(value, "id", &path)?,
        system,
        lines: strings(value, "lines", &path)?,
        neutral: string(value, "neutral", &path)?,
        line_to_neutral_v: number(value, "line_to_neutral_v", &path)?,
        continuous_a: number(value, "continuous_a", &path)?,
        surge,
        dc: dc.as_ref().map(|dc| dc.supply),
    };
    let elements = inverter.elements().map_err(coupled::Rejected::Built)?;
    inverters.forming = Some((inverter, dc));
    Ok(elements)
}

/// `elements[index]` of kind `grid_following_inverter`.
pub(super) fn parse_following(
    value: &J,
    index: usize,
    inverters: &mut Inverters,
) -> Result<Element, coupled::Rejected> {
    let path = format!("elements[{index}]");
    let keys = [
        "id",
        "kind",
        "pos",
        "neg",
        "setpoint_va",
        "current_limit_a",
        "dc",
    ];
    object(value, &keys, &path)?;
    let dc = parse_dc(value, &path)?;
    let inverter = GridFollowingInverter {
        id: string(value, "id", &path)?,
        pos: string(value, "pos", &path)?,
        neg: string(value, "neg", &path)?,
        setpoint_va: complex_field(value, "setpoint_va", &path)?,
        current_limit_a: number(value, "current_limit_a", &path)?,
        dc: dc.as_ref().map(|dc| dc.supply),
    };
    let element = inverter.element().map_err(coupled::Rejected::Built)?;
    inverters.following.push(Following { inverter, dc });
    Ok(element)
}

/// The `island` block, required exactly when the request has a grid-forming
/// inverter, and the grid-following ones. `solve` is the request's `nonlinear`
/// controls and `shaft_loads` its loaded motors.
pub(super) fn island(
    root: &J,
    inverters: Inverters,
    solve: Option<NonlinearControls>,
    shaft_loads: Option<&ShaftLoadControls>,
) -> Result<(Option<Island>, Vec<Following>), Failure> {
    let Inverters { forming, following } = inverters;
    if forming.is_some() || !following.is_empty() {
        let mut blocks = ANOTHER_STATE.to_vec();
        if forming.is_some() {
            // The conductors' temperatures would change the demand.
            blocks.push("thermal");
        }
        if let Some(name) = blocks.iter().find(|name| root.get(name).is_some()) {
            return Err(refused(
                "acnet.unsupported",
                format!(
                    "an inverter with {name}: its elements stand for it in the one steady state the request declares, and not in a fault, at another load or at another frequency"
                ),
            ));
        }
    }
    let (block, (inverter, dc)) = match (root.get("island"), forming) {
        (None, None) => return Ok((None, following)),
        (Some(block), Some(forming)) => (block, forming),
        (None, Some(_)) => {
            return Err(bad("a grid_forming_inverter needs the island block"));
        }
        (Some(_), None) => return Err(bad("island without a grid_forming_inverter")),
    };
    object(block, &["duration_s"], "island")?;
    let duration_s = match field(block, "duration_s", "island")? {
        J::Null => None,
        _ => Some(number(block, "duration_s", "island")?),
    };
    let controls = IslandControls {
        duration_s,
        solve,
        shaft_loads: shaft_loads.cloned(),
    };
    Ok((
        Some(Island {
            inverter,
            dc,
            controls,
        }),
        following,
    ))
}

/// The island's network with any motors at their slips, and the receipt's
/// `island` object, any `shaft_loads` object after it, each followed by a
/// comma.
pub(super) fn settle(
    spec: &NetworkSpec,
    island: &Island,
) -> Result<(NetworkSpec, String), Refusal> {
    let Island {
        inverter,
        dc,
        controls,
    } = island;
    let report =
        in_cx(|cx| fs_acnet::solve_island(spec, inverter, controls, cx)).map_err(|e| Refusal {
            failure: solve_failure(&e, None),
            fields: refusal_fields(&e),
        })?;
    let mut fields = render_island(&report, inverter, dc.as_ref(), controls)?;
    let network = match (&report.shaft_loads, &controls.shaft_loads) {
        (Some(carried), Some(loads)) => {
            fields += &shaft::render(carried, loads)?;
            carried.network.clone()
        }
        _ => spec.clone(),
    };
    Ok((network, fields))
}

/// The typed fields of a refusal, each preceded by a comma.
fn refusal_fields(e: &AcNetError) -> String {
    // A demand with no finite value has no JSON number.
    let number = |x: f64| num(x, "demand").unwrap_or_else(|_| "null".to_string());
    let time = |x: Option<f64>| x.map_or_else(|| "null".to_string(), number);
    match e {
        AcNetError::SourceCurrentLimitExceeded {
            element,
            demand_a,
            limit,
            duration_s,
        } => format!(
            ",\"source_current_limit_exceeded\":{{\"source\":{},\"demand_a\":{},\"limit_a\":{},\"limit_duration_s\":{},\"duration_s\":{}}}",
            quote(element),
            number(*demand_a),
            number(limit.current_a),
            time(limit.duration_s),
            time(*duration_s),
        ),
        AcNetError::SourcePowerExceeded {
            element,
            demand_w,
            available_w,
        } => format!(
            ",\"source_power_exceeded\":{{\"source\":{},\"demand_w\":{},\"available_w\":{}}}",
            quote(element),
            number(*demand_w),
            number(*available_w),
        ),
        AcNetError::ShaftLoadNotCarried { .. } => shaft::refusal_fields(e),
        _ => nonlinear::refusal_fields(e),
    }
}

/// `null`, or what stands behind an inverter at `path`.
fn dc_json(dc: Option<&Dc>, path: &str) -> Result<String, Failure> {
    let Some(dc) = dc else {
        return Ok("null".into());
    };
    let card = dc.card.as_ref().map_or_else(String::new, |card| {
        let [id, source, license] = card.each_ref().map(|s| quote(s));
        format!(",\"card\":{{\"id\":{id},\"source\":{source},\"license\":{license}}}")
    });
    Ok(format!(
        "{{\"available_w\":{},\"efficiency\":{}{card}}}",
        num(dc.supply.available_w, &format!("{path}.available_w"))?,
        num(dc.supply.efficiency, &format!("{path}.efficiency"))?,
    ))
}

fn render_island(
    report: &IslandSolution,
    inverter: &GridFormingInverter,
    dc: Option<&Dc>,
    controls: &IslandControls,
) -> Result<String, Failure> {
    let at = |key: &str| format!("island.{key}");
    let system = match inverter.system {
        InverterSystem::SinglePhase => "single_phase_2wire",
        InverterSystem::SplitPhase => "split_phase_3wire",
        InverterSystem::Wye => "wye_4wire",
    };
    let lines = report
        .lines
        .iter()
        .enumerate()
        .map(|(k, line)| {
            Ok(format!(
                "{{\"node\":{},\"current\":{},\"power_va\":{}}}",
                quote(&line.node),
                complex(line.current_a, &at(&format!("lines[{k}].current")))?,
                complex(line.power_va, &at(&format!("lines[{k}].power_va")))?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let CurrentLimit {
        current_a,
        duration_s,
    } = report.limit;
    Ok(format!(
        "\"island\":{{\"id\":{},\"system\":\"{system}\",\"line_to_neutral_v\":{},\"lines\":[{}],\"demand_a\":{},\"duration_s\":{},\"limit\":{{\"current_a\":{},\"duration_s\":{}}},\"power_w\":{},\"dc\":{},\"no_claim\":{}}},",
        quote(&inverter.id),
        num(inverter.line_to_neutral_v, &at("line_to_neutral_v"))?,
        lines.join(","),
        num(report.demand_a, &at("demand_a"))?,
        opt(controls.duration_s, &at("duration_s"))?,
        num(current_a, &at("limit.current_a"))?,
        opt(duration_s, &at("limit.duration_s"))?,
        num(report.power_w, &at("power_w"))?,
        dc_json(dc, &at("dc"))?,
        quote(report.no_claim),
    ))
}

/// The receipt's `grid_following_inverters` in the solution `r`, followed by a
/// comma; empty without any.
pub(super) fn render(
    following: &[Following],
    r: &NetworkReport,
    prefix: &str,
) -> Result<String, Failure> {
    let rows = following
        .iter()
        .enumerate()
        .map(|(k, Following { inverter, dc })| {
            let at = |key: &str| format!("{prefix}grid_following_inverters[{k}].{key}");
            let state = inverter.state(r).map_err(|e| solve_failure(&e, None))?;
            let limits: Vec<&str> = [
                (state.dc_power_limited, "\"dc_power\""),
                (state.current_limited, "\"current\""),
            ]
            .into_iter()
            .filter_map(|(active, name)| active.then_some(name))
            .collect();
            Ok(format!(
                "{{\"id\":{},\"limits\":[{}],\"setpoint_va\":{},\"power_va\":{},\"voltage\":{},\"current\":{},\"current_limit_a\":{},\"dc\":{}}}",
                quote(&inverter.id),
                limits.join(","),
                complex(inverter.setpoint_va, &at("setpoint_va"))?,
                complex(state.power_va, &at("power_va"))?,
                complex(state.voltage_v, &at("voltage"))?,
                complex(state.current_a, &at("current"))?,
                num(inverter.current_limit_a, &at("current_limit_a"))?,
                dc_json(dc.as_ref(), &at("dc"))?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(if rows.is_empty() {
        String::new()
    } else {
        format!("\"grid_following_inverters\":[{}],", rows.join(","))
    })
}
