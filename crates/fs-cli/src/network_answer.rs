//! What a cooling network's result says, for the person who started it: the temperature that was asked about, whether
//! it stays within its limit, what a search or a set of varied runs found, and where the heat goes.
//!
//! Every number is read from the result that `--json` prints and a ledger keeps. A limit that the solver saw broken is
//! called broken, and a run that stopped early is not given an answer.

use std::fmt::Write as _;

use crate::cli_output::{amount, escape_text, figure};
use crate::json_read::JsonValue;
use crate::{CommandOutput, OutputMode};

/// The most walls, air streams, joints or settings that are listed; `--json` has all of them.
const MOST: usize = 6;
/// Below this distance to a limit, in kelvin, two decimals show the limit itself.
const JUST: f64 = 0.005;
const FILM: &str = "W/(m²·K)";

/// The result as the terminal shows it. The ledger has kept the JSON by the time this is called.
pub(crate) fn shown(mode: OutputMode, mut out: CommandOutput) -> CommandOutput {
    if mode == OutputMode::Text
        && let Ok(result) = JsonValue::parse(&out.stdout)
        && let Some(lines) = said(&result)
    {
        out.stdout = String::from("result\n");
        for line in lines {
            let _ = writeln!(out.stdout, "  {line}");
        }
        out.stdout
            .push_str("  every number: the same command with --json\n");
    }
    out
}

/// `None` for a document that is not one of these results; it is then printed as it is.
fn said(result: &JsonValue) -> Option<Vec<String>> {
    match result.str_field("schema")? {
        "frankensim.cooling-network.result.v1" => network(result),
        "frankensim.cooling-component-design.result.v1" => allocation(result),
        "frankensim.cooling-network-uq.design.v1" => choices(result),
        schema if schema.starts_with("frankensim.cooling-network-uq.") => varied(result),
        _ => None,
    }
}

fn list<'a>(value: &'a JsonValue, key: &str) -> &'a [JsonValue] {
    value
        .get(key)
        .and_then(JsonValue::as_array)
        .unwrap_or_default()
}

fn part<'a>(value: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    value.get(key).filter(|found| found.as_object().is_some())
}

/// A temperature in the unit of the file and in the one that people read.
fn warm(kelvin: f64) -> String {
    format!("{} ({:.1} °C)", amount(kelvin, "K"), kelvin - 273.15)
}

fn named(value: &JsonValue, key: &str) -> Option<String> {
    Some(format!("`{}`", escape_text(value.str_field(key)?)))
}

fn many(count: f64, one: &str, more: &str) -> String {
    format!("{count:.0} {}", if count == 1.0 { one } else { more })
}

/// A share of a whole. An estimate from samples does not deserve more digits.
fn share(fraction: f64) -> String {
    let percent = 100.0 * fraction;
    if percent < 1.0 {
        "less than 1 %".to_owned()
    } else {
        format!("{percent:.0} %")
    }
}

/// Four digits of a bound that a search found, rounded to the side on which the limit still holds.
fn bound(value: f64, least: bool) -> String {
    let short = format!("{value:.3e}");
    let near = short.parse().unwrap_or(value);
    let last_digit = short
        .split_once('e')
        .and_then(|(_, power)| power.parse::<i32>().ok())
        .and_then(|power| format!("1e{}", power - 3).parse::<f64>().ok())
        .unwrap_or(0.0);
    figure(if least && near < value {
        near + last_digit
    } else if !least && near > value {
        near - last_digit
    } else {
        near
    })
}

/// Whether a limit holds. `broken` is the moment at which the solver first saw it broken.
fn verdict(kelvin: f64, limit: Option<f64>, broken: Option<f64>) -> String {
    let Some(limit) = limit else {
        return "the file gives no limit".to_owned();
    };
    let left = limit - kelvin;
    let answer = if let Some(seconds) = broken {
        format!(
            "no, it is first seen above that at {}",
            amount(seconds, "s")
        )
    } else if left < 0.0 {
        format!("no, that is {} K too much", figure(-left))
    } else if left < JUST {
        "yes, just".to_owned()
    } else {
        format!("yes, {} K to spare", figure(left))
    };
    format!(
        "it has to stay at or below {}: {answer}",
        amount(limit, "K")
    )
}

/// The temperature that a file asks about.
struct Asked {
    name: String,
    kelvin: f64,
    place: String,
}

impl Asked {
    fn read(result: &JsonValue) -> Option<Self> {
        let objective = part(result, "objective")?;
        let at: Vec<String> = list(objective, "position_m")
            .iter()
            .filter_map(JsonValue::as_f64)
            .map(figure)
            .collect();
        Some(Self {
            name: named(objective, "region").map_or_else(
                || "the hottest point".to_owned(),
                |wall| format!("wall {wall} on average"),
            ),
            // A search may work with a smooth bound above the hottest point. The point itself is what was asked for.
            kelvin: objective
                .f64_field("actual_maximum_k")
                .or_else(|| objective.f64_field("value_k"))?,
            place: if at.is_empty() {
                String::new()
            } else {
                format!(" at x, y, z = {} m", at.join(", "))
            },
        })
    }

    fn now(&self) -> String {
        format!("{}{}", warm(self.kelvin), self.place)
    }
}

fn network(result: &JsonValue) -> Option<Vec<String>> {
    let asked = Asked::read(result)?;
    let mut lines = searched(result, &asked);
    let run = part(result, "transient");
    if let Some(run) = run {
        lines.extend(history(result, run, &asked)?);
    } else if lines.is_empty() {
        lines.push(format!(
            "{} is {}; {}",
            asked.name,
            asked.now(),
            verdict(asked.kelvin, None, None)
        ));
    }
    lines.extend(balance(result, run.is_some()));
    lines.extend(checked(result));
    if run.is_some() {
        lines
            .push("the peak and the limit are read at the computed times, not between them".into());
    }
    lines.push("no error is estimated: these are the numbers of the model in the file".into());
    Some(lines)
}

/// The peak of a run in time, how it ends, and where its heat went.
fn history(result: &JsonValue, run: &JsonValue, asked: &Asked) -> Option<Vec<String>> {
    let cycles = part(result, "repeated_cycles");
    let whole = cycles.unwrap_or(run);
    let peak = whole.f64_field("sampled_peak_objective_k")?;
    let mut lines = vec![format!(
        "{} reaches {} at {}; {}",
        asked.name,
        warm(peak),
        amount(whole.f64_field("sampled_peak_time_s")?, "s"),
        verdict(
            peak,
            whole.f64_field("temperature_limit_k"),
            whole.f64_field("first_sampled_violation_s"),
        )
    )];
    if let Some(cycles) = cycles {
        let settled = if cycles.str_field("status") == Some("periodic-field-tolerance-met") {
            ", until one was like the one before"
        } else {
            ""
        };
        lines.push(format!(
            "that is over {} of {}{settled}; at the end it is {}",
            many(cycles.f64_field("cycles_completed")?, "cycle", "cycles"),
            amount(cycles.f64_field("cycle_duration_s")?, "s"),
            asked.now()
        ));
        if let Some(fan) = part(cycles, "fan_controller") {
            lines.push(format!(
                "the thermostat changed the fan's speed {}; at the end it runs at {} times the planned speed",
                many(fan.f64_field("switches")?, "time", "times"),
                figure(fan.f64_field("final_speed_multiplier")?)
            ));
        }
    } else {
        lines.push(format!(
            "at the end, after {}, it is {}",
            amount(run.f64_field("time_s")?, "s"),
            asked.now()
        ));
    }
    lines.extend(energy(whole));
    let liquid = list(result, "solid_liquid_mass_fractions")
        .iter()
        .filter_map(JsonValue::as_f64);
    let (least, most) = liquid.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), now| {
        (low.min(now), high.max(now))
    });
    if least <= most {
        lines.push(if most <= 0.0 {
            "at the end none of the solid is molten".to_owned()
        } else if least >= 1.0 {
            "at the end all of the solid is molten".to_owned()
        } else {
            format!(
                "at the end the solid is molten to {} % where it is least and to {} % where it is most",
                figure(100.0 * least),
                figure(100.0 * most)
            )
        });
    }
    Some(lines)
}

/// Where the heat of a run in time went.
fn energy(run: &JsonValue) -> Option<String> {
    let went = |key: &str, out: &str, back: &str| {
        run.f64_field(key)
            .filter(|joules| *joules != 0.0)
            .map(|joules| {
                let way = if joules > 0.0 { out } else { back };
                way.replace('#', &amount(joules.abs(), "J"))
            })
    };
    let ways: Vec<String> = [
        went("air_energy_gain_j", "the air took #", "the air gave #"),
        went(
            "radiative_energy_loss_j",
            "radiation took #",
            "radiation gave #",
        ),
        went(
            "stored_energy_change_j",
            "# stayed in the solid",
            "# came out of the solid",
        ),
    ]
    .into_iter()
    .flatten()
    .collect();
    let made = format!(
        "{} of heat was made in the solid",
        amount(run.f64_field("input_energy_j")?, "J")
    );
    Some(if ways.is_empty() {
        made
    } else {
        format!("{made}: {}", ways.join(", "))
    })
}

/// What a search found, with the verdict for a steady state. A search over a run in time leaves that to the run.
fn searched(result: &JsonValue, asked: &Asked) -> Vec<String> {
    let then = |found: &JsonValue, limit: &str| {
        format!(
            "{} is then {}; {}",
            asked.name,
            asked.now(),
            verdict(asked.kelvin, found.f64_field(limit), None)
        )
    };
    let edge = |found: &JsonValue| match found.str_field("status") {
        Some("minimum-feasible") => ", the least that the file allows",
        Some("maximum-feasible" | "both-bounds-feasible") => ", the most that the file allows",
        _ => "",
    };
    let mut lines = Vec::new();
    if let Some(found) = part(result, "design")
        && let (Some(wall), Some(film)) = (
            named(found, "surface"),
            found.f64_field("selected_htc_w_m2_k"),
        )
    {
        lines.push(format!(
            "wall {wall} needs at least {} {FILM} of heat transfer to the air{}",
            bound(film, true),
            edge(found)
        ));
        lines.push(then(found, "limit_k"));
    }
    if let Some(found) = part(result, "fan_speed_design")
        && let Some(speed) = found.f64_field("selected_speed_ratio")
    {
        lines.push(format!(
            "the fan has to turn at {} times the speed of its curve or faster{}",
            bound(speed, true),
            edge(found)
        ));
        lines.push(then(found, "temperature_limit_k"));
    }
    if let Some(found) = part(result, "recirculation_design")
        && let (Some(fraction), Some(supply), Some(back)) = (
            found.f64_field("selected_fraction"),
            found.f64_field("supply_node"),
            found.f64_field("return_node"),
        )
    {
        // The search takes either slope: more exhaust may heat the part or cool it.
        let failed = found
            .path(&["failed_endpoint", "fraction"])
            .and_then(JsonValue::as_f64);
        let (least, note) = match failed {
            Some(other) if other < fraction => (true, "; a little less would be too little"),
            Some(_) => (false, "; a little more would be too much"),
            None => (false, edge(found)),
        };
        lines.push(format!(
            "{} % of the air that goes in at node {supply} may come back from node {back}{note}",
            bound(100.0 * fraction, least)
        ));
        lines.push(then(found, "temperature_limit_k"));
    }
    if let Some(found) = part(result, "transient_power_design")
        && let Some(times) = found.f64_field("selected_power_multiplier")
    {
        lines.push(format!(
            "the heat may be up to {} times what the file gives{}; the numbers here are for that",
            bound(times, false),
            edge(found)
        ));
    }
    if let Some(found) = part(result, "transient_fan_speed_design")
        && let Some(times) = found.f64_field("selected_speed_multiplier")
    {
        lines.push(format!(
            "the fan needs at least {} times its planned speed{}; the numbers here are for that",
            bound(times, true),
            edge(found)
        ));
    }
    if let Some(found) = part(result, "resistance_design") {
        let cases = found
            .get("operating_envelope")
            .map(|envelope| list(envelope, "cases"))
            .unwrap_or_default();
        if cases.is_empty() {
            lines.push(format!(
                "with the settings below, {}",
                then(found, "temperature_limit_k").replacen(" is then ", " is ", 1)
            ));
        } else {
            lines.push("with the settings below, in each operating case:".to_owned());
        }
        lines.extend(cases.iter().filter_map(case));
        lines.extend(settings(found));
    }
    lines
}

/// One operating case of a design, with its own question and its own limit.
fn case(case: &JsonValue) -> Option<String> {
    let asked = Asked::read(case.get("result")?)?;
    Some(format!(
        "{}: {} is {}; {}",
        named(case, "name")?,
        asked.name,
        warm(asked.kelvin),
        verdict(asked.kelvin, case.f64_field("temperature_limit_k"), None)
    ))
}

/// The dampers and the fan speed that a design settled on.
fn settings(found: &JsonValue) -> Vec<String> {
    let mut lines: Vec<String> = list(found, "controls")
        .iter()
        .filter_map(|row| {
            Some(format!(
                "flow resistance of {}: {} times the given one, {}",
                named(row, "branch")?,
                figure(row.f64_field("multiplier")?),
                amount(row.f64_field("selected_resistance_pa_s2_m6")?, "Pa·s²/m⁶")
            ))
        })
        .collect();
    shorten(&mut lines);
    if let Some(times) =
        part(found, "fan_speed_control").and_then(|row| row.f64_field("multiplier"))
    {
        lines.push(format!("fan speed: {} times the given one", figure(times)));
    }
    lines
}

fn shorten(lines: &mut Vec<String>) {
    if lines.len() > MOST {
        let more = lines.len() - MOST;
        lines.truncate(MOST);
        lines.push(format!("and {more} more like these"));
    }
}

/// Where the heat goes: the walls, the air, the fan, the joints and radiation, at the end of a run in time.
fn balance(result: &JsonValue, in_time: bool) -> Vec<String> {
    let when = if in_time { "at the end, " } else { "" };
    let mut lines = Vec::new();
    if let Some(watts) = result
        .f64_field("source_w")
        .filter(|watts| !in_time && *watts != 0.0)
    {
        lines.push(format!(
            "{} of heat is made in the solid",
            amount(watts, "W")
        ));
    }
    let mut add = |mut rows: Vec<String>| {
        shorten(&mut rows);
        lines.append(&mut rows);
    };
    add(list(result, "walls")
        .iter()
        .filter_map(|row| {
            let heat = row.f64_field("outward_heat_w")?;
            Some(format!(
                "{when}wall {}: {} on average, the air {} {} at {}",
                named(row, "region")?,
                amount(row.f64_field("mean_temperature_k")?, "K"),
                if heat < 0.0 { "gives it" } else { "takes" },
                amount(heat.abs(), "W"),
                amount(row.f64_field("htc_w_m2_k")?, FILM)
            ))
        })
        .collect());
    add(list(result, "branches")
        .iter()
        .filter_map(|row| {
            Some(format!(
                "{when}air stream {}: {}, in at {} and out at {}",
                named(row, "name")?,
                amount(row.f64_field("flow_m3_s")?, "m³/s"),
                amount(row.f64_field("inlet_k")?, "K"),
                amount(row.f64_field("outlet_k")?, "K")
            ))
        })
        .collect());
    add(part(result, "fan")
        .and_then(|fan| {
            let speed = fan.f64_field("speed_ratio")?;
            Some(format!(
                "{when}fan {}: {} against {}{}, {} into the air; {}",
                named(fan, "name")?,
                amount(fan.f64_field("flow_m3_s")?, "m³/s"),
                amount(fan.f64_field("static_pressure_pa")?, "Pa"),
                if speed == 1.0 {
                    String::new()
                } else {
                    format!(" at {} times the speed of its curve", figure(speed))
                },
                amount(fan.f64_field("air_power_w")?, "W"),
                fan.f64_field("electrical_power_w").map_or_else(
                    || "its motor needs more than that".to_owned(),
                    |watts| format!("its motor needs {}", amount(watts, "W"))
                )
            ))
        })
        .into_iter()
        .collect());
    add(list(result, "contacts")
        .iter()
        .filter_map(|row| {
            let heat = row.f64_field("heat_a_to_b_w")?;
            let mut sides = (
                named(row, "side_a_material")?,
                named(row, "side_b_material")?,
            );
            if heat < 0.0 {
                std::mem::swap(&mut sides.0, &mut sides.1);
            }
            Some(format!(
                "{when}joint {}: {} from {} to {}, {} K between its two sides",
                named(row, "name")?,
                amount(heat.abs(), "W"),
                sides.0,
                sides.1,
                figure(row.f64_field("mean_jump_a_minus_b_k")?.abs())
            ))
        })
        .collect());
    if let Some(radiation) = part(result, "radiation") {
        lines.extend(glow(radiation).map(|line| format!("{when}{line}")));
    }
    lines
}

/// The heat that radiation carries: between the walls of a closed space, or to and from what surrounds the part.
fn glow(radiation: &JsonValue) -> Option<String> {
    if radiation.str_field("model")?.starts_with("closed") {
        let given: f64 = list(radiation, "surfaces")
            .iter()
            .filter_map(|row| row.f64_field("outward_heat_w"))
            .filter(|watts| *watts > 0.0)
            .sum();
        return Some(format!(
            "radiation carries {} between the walls",
            amount(given, "W")
        ));
    }
    let watts = radiation.f64_field("radiative_out_w")?;
    let heat = amount(watts.abs(), "W");
    Some(if watts < 0.0 {
        format!("radiation brings {heat} to the part")
    } else {
        format!("radiation takes {heat} from the part")
    })
}

/// What finer meshes and shorter time steps changed, where the file asked for them.
fn checked(result: &JsonValue) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(study) = part(result, "mesh_convergence")
        && let (Some(meshes), Some(change), Some(allowed)) = (
            study.f64_field("meshes_solved"),
            study.f64_field("achieved_change_k"),
            study.f64_field("temperature_tolerance_k"),
        )
    {
        lines.push(format!(
            "{}, each finer than the one before: the last one changed the temperature by {} K, and {} K were allowed",
            many(meshes, "mesh", "meshes"),
            figure(change),
            figure(allowed)
        ));
    }
    if let Some(study) = result
        .path(&["transient", "time_convergence"])
        .or_else(|| result.get("time_convergence"))
        && let (Some(runs), Some(allowed), Some(change)) = (
            study.f64_field("trajectories_solved"),
            study.f64_field("temperature_tolerance_k"),
            list(study, "history")
                .last()
                .and_then(|row| row.f64_field("sampled_peak_change_k")),
        )
    {
        lines.push(format!(
            "{}, each with shorter time steps than the one before: the last one changed the peak by {} K, and {} K were allowed",
            many(runs, "run", "runs"),
            figure(change.abs()),
            figure(allowed)
        ));
    }
    lines
}

/// The powers that a file's components may have together, the first in the list served first.
fn allocation(result: &JsonValue) -> Option<Vec<String>> {
    let rows = list(result, "selected");
    let mut lines = Vec::new();
    if result.str_field("status") != Some("priority-allocation-complete") {
        lines.push(format!(
            "stopped before the end: {}; {:.0} of {} powers are settled, the others may be higher than here",
            escape_text(result.str_field("reason").unwrap_or("no reason is given")),
            result.f64_field("completed_priorities")?,
            rows.len()
        ));
    }
    for row in rows {
        let (watts, most) = (
            row.f64_field("selected_power_w")?,
            row.f64_field("max_power_w")?,
        );
        lines.push(format!(
            "{}, interval {:.0}: {}",
            named(row, "component")?,
            row.f64_field("interval")?,
            if watts == most {
                format!("{}, the most that the file allows", amount(watts, "W"))
            } else {
                format!("up to {} W of {}", bound(watts, false), amount(most, "W"))
            }
        ));
    }
    let asked = Asked::read(result.get("cooling_result")?)?;
    let peak = result.f64_field("selected_sampled_peak_k")?;
    lines.push(format!(
        "{} then reaches {}; {}",
        asked.name,
        warm(peak),
        verdict(peak, result.f64_field("temperature_limit_k"), None)
    ));
    let limits = part(result, "thermal_constraints")
        .map(|all| list(all, "rows"))
        .unwrap_or_default();
    // The first row repeats the temperature that was just told.
    for row in limits
        .iter()
        .filter(|row| row.str_field("name") != Some("primary"))
    {
        let peak = row.f64_field("sampled_peak_k")?;
        lines.push(format!(
            "{} reaches {} at {}; {}",
            named(row, "name")?,
            warm(peak),
            amount(row.f64_field("sampled_peak_time_s")?, "s"),
            verdict(peak, row.f64_field("temperature_limit_k"), None)
        ));
    }
    lines
        .push("the first in the list got its power first; another order gives other powers".into());
    lines.push("the peak and the limit are read at the computed times, not between them".into());
    lines.push("no error is estimated: these are the numbers of the model in the file".into());
    Some(lines)
}

/// The quantity of a set of varied runs.
fn observed(result: &JsonValue) -> String {
    let kind = result
        .path(&["qoi", "kind"])
        .and_then(JsonValue::as_str)
        .unwrap_or_default();
    match kind {
        "max_solid_temperature" => "the hottest point".to_owned(),
        "mean_wall_region" => "the wall that the file asks about".to_owned(),
        "transient-sampled-peak" => "the peak".to_owned(),
        _ => "the temperature that the file asks about".to_owned(),
    }
}

/// How many of the runs of a set kept the limit.
fn compliant(result: &JsonValue) -> Option<String> {
    let limit = result.f64_field("temperature_limit_k")?;
    [
        ("empirical_probability_of_compliance", "samples_evaluated"),
        ("estimated_probability_of_compliance", "samples_evaluated"),
        ("held_out_probability_of_compliance", "validation_samples"),
        (
            "raw_production_probability_of_compliance",
            "production_samples_evaluated",
        ),
    ]
    .iter()
    .find_map(|(kept, runs)| {
        let all = result.f64_field(runs)?;
        Some(format!(
            "{:.0} of {} stay at or below the limit of {}",
            (result.f64_field(kept)? * all).round(),
            many(all, "run", "runs"),
            amount(limit, "K")
        ))
    })
}

/// The two ends of a pair of numbers.
fn ends(result: &JsonValue, key: &str) -> Option<(f64, f64)> {
    let row = list(result, key);
    Some((row.first()?.as_f64()?, row.last()?.as_f64()?))
}

/// The answer to `is the chance to keep the limit high enough?`.
fn decided(result: &JsonValue, what: &str) -> Option<String> {
    let (answer, than) = match result.str_field("decision")? {
        "meets-probability-target" => ("yes,", "at least"),
        "below-probability-target" => ("no,", "less than"),
        _ => ("not decided yet whether", "at least"),
    };
    let answer = format!(
        "{answer} the chance that {what} stays at or below {} is {than} {} %",
        amount(result.f64_field("temperature_limit_k")?, "K"),
        figure(100.0 * result.f64_field("required_probability")?)
    );
    let sure = result
        .f64_field("alpha")
        .map(|alpha| format!(" ({} % confidence)", figure(100.0 * (1.0 - alpha))))
        .unwrap_or_default();
    let range = ends(result, "probability_confidence_sequence")
        .or_else(|| ends(result, "compliance_probability_confidence_sequence"))
        .map(|(low, high)| {
            format!(
                "; it is between {} % and {} %{sure}",
                figure(100.0 * low),
                figure(100.0 * high)
            )
        })
        .unwrap_or_default();
    Some(format!("{answer}{range}"))
}

/// How far a set of runs came that stopped early, and how to go on.
fn unfinished(result: &JsonValue, runs: f64) -> Option<String> {
    let planned = result
        .f64_field("samples_planned")
        .filter(|planned| *planned > runs)?;
    let on = named(result, "checkpoint")
        .map(|file| format!("; to go on, add --resume {file} and a new --checkpoint file"))
        .unwrap_or_default();
    Some(format!(
        "{runs:.0} of {} are done{on}",
        many(planned, "run", "runs")
    ))
}

/// What a set of runs with varied inputs found.
fn varied(result: &JsonValue) -> Option<Vec<String>> {
    let what = observed(result);
    let runs = result
        .f64_field("samples_evaluated")
        .or_else(|| result.f64_field("model_calls_evaluated"))?;
    let mut lines = Vec::new();
    lines.extend(decided(result, &what));
    if let Some(mean) = result.f64_field("mean_k") {
        let spread = result
            .f64_field("sampling_standard_error_k")
            .or_else(|| result.f64_field("between_replicate_standard_error_k"))
            .map(|kelvin| format!(", with a standard error of {} K", figure(kelvin)))
            .unwrap_or_default();
        lines.push(format!(
            "{what} is {} on average over {}{spread}",
            warm(mean),
            many(runs, "run", "runs")
        ));
    }
    if let Some(mean) = result.f64_field("surrogate_mean_k") {
        lines.push(format!(
            "{what} is {} on average, by a formula fitted to {}",
            warm(mean),
            many(result.f64_field("training_samples")?, "run", "runs")
        ));
        lines.push(format!(
            "{} that the fit did not see differ from the formula by {} K",
            many(result.f64_field("validation_samples")?, "run", "runs"),
            figure(result.f64_field("validation_rmse_k")?)
        ));
    }
    if let Some((low, high)) = ends(result, "empirical_bounds_k")
        .or_else(|| ends(result, "raw_production_empirical_bounds_k"))
    {
        lines.push(format!(
            "the lowest run gives {}, the highest {}",
            amount(low, "K"),
            amount(high, "K")
        ));
    }
    lines.extend(compliant(result));
    if let Some(chance) = result.f64_field("estimated_failure_probability") {
        let error = result
            .f64_field("failure_standard_error")
            .or_else(|| result.f64_field("failure_probability_standard_error"))
            .map(|error| format!(", with a standard error of {} %", figure(100.0 * error)))
            .unwrap_or_default();
        lines.push(format!(
            "the chance that {what} is above {} is {} %{error}",
            amount(result.f64_field("temperature_limit_k")?, "K"),
            figure(100.0 * chance)
        ));
    }
    let mut causes: Vec<(f64, String)> = list(result, "effects")
        .iter()
        .filter_map(|row| {
            let (part, note) = row
                .f64_field("total_order")
                .map(|part| (part, ", together with the other inputs"))
                .or_else(|| Some((row.f64_field("index")?, "")))?;
            Some((
                part,
                format!(
                    "{} causes {} of the spread{note}",
                    named(row, "parameter")?,
                    share(part)
                ),
            ))
        })
        .collect();
    causes.sort_by(|a, b| b.0.total_cmp(&a.0));
    lines.extend(causes.into_iter().map(|(_, line)| line));
    if lines.is_empty() {
        // Only the count of a run that was stopped is known, and that is no answer.
        return Some(vec![format!(
            "no answer yet: {}",
            unfinished(result, runs)?
        )]);
    }
    if result.str_field("status") == Some("decision-reached") {
        lines.push(format!(
            "{} were enough to say so",
            many(runs, "run", "runs")
        ));
    } else {
        lines.extend(unfinished(result, runs));
    }
    lines.push(
        "the inputs vary as the file says; no error of the model itself is estimated".to_owned(),
    );
    Some(lines)
}

/// Which of the listed fan speeds or heat loads keeps the limit often enough.
fn choices(result: &JsonValue) -> Option<Vec<String>> {
    let setting = match result.str_field("control")? {
        "fan-speed-multiplier" => "times the planned fan speed",
        "workload-power-multiplier" => "times the given heat",
        _ => return None,
    };
    let goal = format!(
        "a chance of at least {} % to stay at or below {}",
        figure(100.0 * result.f64_field("required_probability")?),
        amount(result.f64_field("temperature_limit_k")?, "K")
    );
    let mut lines = vec![match result.str_field("status")? {
        "selected" => format!(
            "take {} {setting}: it has {goal}",
            figure(result.f64_field("selected_multiplier")?)
        ),
        "no-qualified-candidate" => format!("none of the listed settings has {goal}"),
        _ => match result.f64_field("qualified_multiplier") {
            Some(times) => format!(
                "not decided yet: {} {setting} has {goal}, but a better one is still open",
                figure(times)
            ),
            None => format!("not decided yet which setting has {goal}"),
        },
    }];
    for row in list(result, "candidates") {
        let runs = row.f64_field("samples_evaluated")?;
        let answer = match row.str_field("decision")? {
            "meets-probability-target" => "yes",
            "below-probability-target" => "no",
            "not-evaluated" => "not run, no answer",
            _ => "not decided yet",
        };
        let kept = row
            .f64_field("empirical_probability_of_compliance")
            .map(|kept| {
                format!(
                    ", {:.0} of {} stay at or below the limit",
                    (kept * runs).round(),
                    many(runs, "run", "runs")
                )
            })
            .unwrap_or_default();
        lines.push(format!(
            "{} {setting}: {answer}{kept}",
            figure(row.f64_field("multiplier")?)
        ));
    }
    lines.push(
        "the inputs vary as the file says; no error of the model itself is estimated".to_owned(),
    );
    Some(lines)
}

#[cfg(test)]
mod tests {
    use super::{bound, shown};
    use crate::{CommandOutput, OutputMode};

    /// The start and the end of every result of a steady network that was solved without a search.
    const NETWORK: &str =
        r#""schema":"frankensim.cooling-network.result.v1","walls":[],"branches":[]"#;

    fn printed(mode: OutputMode, result: &str) -> String {
        shown(
            mode,
            CommandOutput {
                exit_code: 0,
                stdout: result.to_owned(),
                stderr: String::new(),
            },
        )
        .stdout
    }

    /// The lines between the heading and the way to the full result.
    fn lines(result: &str) -> Vec<String> {
        let text = printed(OutputMode::Text, result);
        let mut lines: Vec<String> = text.lines().map(|line| line.trim().to_owned()).collect();
        assert_eq!(lines.remove(0), "result", "{text}");
        assert_eq!(
            lines.pop().as_deref(),
            Some("every number: the same command with --json")
        );
        lines
    }

    #[test]
    fn json_and_other_documents_stay_as_they_are() {
        let steady = format!(
            r#"{{{NETWORK},"source_w":1,"objective":{{"region":null,"value_k":301.6875,"position_m":[0.025,0.1,0]}}}}"#
        );
        assert_eq!(printed(OutputMode::Json, &steady), steady);
        for other in [
            "Usage: frankensim cooling-network <request.json>\n",
            r#"{"schema":"frankensim.cooling-cht.result.v1"}"#,
            // Nothing can be said about a result without the temperature.
            r#"{"schema":"frankensim.cooling-network.result.v1"}"#,
            "",
        ] {
            assert_eq!(printed(OutputMode::Text, other), other);
        }
    }

    #[test]
    fn a_steady_network_says_how_hot_it_gets_and_where_the_heat_goes() {
        let result = r#"{"schema":"frankensim.cooling-network.result.v1","source_w":1,
            "objective":{"region":null,"value_k":301.6875,"position_m":[0.025,0.1,0]},
            "walls":[{"region":"hot-face","mean_temperature_k":301.1186,"outward_heat_w":1.5,"htc_w_m2_k":50},
                {"region":"warm-inlet","mean_temperature_k":299.5,"outward_heat_w":-0.5,"htc_w_m2_k":80}],
            "branches":[{"name":"main","flow_m3_s":0.003,"inlet_k":300,"outlet_k":300.144}],
            "fan":{"name":"bank","flow_m3_s":0.003,"static_pressure_pa":20,"speed_ratio":1.5,"air_power_w":0.06,
                "electrical_power_w":null},
            "contacts":[{"name":"glue","side_a_material":"spreader","side_b_material":"chip","heat_a_to_b_w":-0.4,
                "mean_jump_a_minus_b_k":-0.8}],
            "radiation":{"model":"closed-gray-diffuse-enclosure","radiative_out_w":0,
                "surfaces":[{"outward_heat_w":1.25},{"outward_heat_w":-1.25}]}}"#;
        assert_eq!(
            lines(result),
            [
                "the hottest point is 301.69 K (28.5 °C) at x, y, z = 0.025, 0.1, 0 m; the file gives no limit",
                "1 W of heat is made in the solid",
                "wall `hot-face`: 301.12 K on average, the air takes 1.5 W at 50 W/(m²·K)",
                "wall `warm-inlet`: 299.50 K on average, the air gives it 0.5 W at 80 W/(m²·K)",
                "air stream `main`: 0.003 m³/s, in at 300.00 K and out at 300.14 K",
                "fan `bank`: 0.003 m³/s against 20 Pa at 1.5 times the speed of its curve, 0.06 W into the air; its motor needs more than that",
                "joint `glue`: 0.4 W from `chip` to `spreader`, 0.8 K between its two sides",
                "radiation carries 1.25 W between the walls",
                "no error is estimated: these are the numbers of the model in the file",
            ]
        );
    }

    #[test]
    fn a_pulse_that_breaks_its_limit_is_told_so_first() {
        let result = |first: &str| {
            format!(
                r#"{{{NETWORK},"source_w":0,"objective":{{"region":null,"value_k":301.7488,"position_m":[0,0.1,0]}},
                "transient":{{"time_s":150,"sampled_peak_objective_k":304.119,"sampled_peak_time_s":30,
                "temperature_limit_k":{first},"input_energy_j":600,"air_energy_gain_j":66.76,
                "stored_energy_change_j":533.24}}}}"#
            )
        };
        let broken = lines(&result(r#"303.25,"first_sampled_violation_s":24.227"#));
        assert_eq!(
            broken,
            [
                "the hottest point reaches 304.12 K (31.0 °C) at 30 s; it has to stay at or below 303.25 K: no, it is first seen above that at 24.23 s",
                "at the end, after 150 s, it is 301.75 K (28.6 °C) at x, y, z = 0, 0.1, 0 m",
                "600 J of heat was made in the solid: the air took 66.76 J, 533.2 J stayed in the solid",
                "the peak and the limit are read at the computed times, not between them",
                "no error is estimated: these are the numbers of the model in the file",
            ]
        );
        let kept = lines(&result(r#"305,"first_sampled_violation_s":null"#));
        assert!(
            kept[0].ends_with("at or below 305.00 K: yes, 0.881 K to spare"),
            "{kept:?}"
        );
        let free = lines(&result("null"));
        assert!(free[0].ends_with("; the file gives no limit"), "{free:?}");
    }

    #[test]
    fn repeated_cycles_give_the_peak_of_all_cycles() {
        let result = format!(
            r#"{{{NETWORK},"source_w":0,"objective":{{"region":null,"value_k":306.37,"position_m":[0,0,0]}},
            "solid_liquid_mass_fractions":[0.25,0.5],
            "transient":{{"time_s":150,"sampled_peak_objective_k":302,"sampled_peak_time_s":30,"temperature_limit_k":308,
                "first_sampled_violation_s":null}},
            "repeated_cycles":{{"status":"periodic-field-tolerance-met","cycles_completed":52,"cycle_duration_s":150,
                "sampled_peak_objective_k":310.04,"sampled_peak_time_s":7680,"temperature_limit_k":308,
                "first_sampled_violation_s":780,"input_energy_j":31200,"air_energy_gain_j":-100,
                "stored_energy_change_j":-5,"fan_controller":{{"switches":1,"final_speed_multiplier":1.4}}}}}}"#
        );
        assert_eq!(
            lines(&result)[..5],
            [
                "the hottest point reaches 310.04 K (36.9 °C) at 7680 s; it has to stay at or below 308.00 K: no, it is first seen above that at 780 s",
                "that is over 52 cycles of 150 s, until one was like the one before; at the end it is 306.37 K (33.2 °C) at x, y, z = 0, 0, 0 m",
                "the thermostat changed the fan's speed 1 time; at the end it runs at 1.4 times the planned speed",
                "31200 J of heat was made in the solid: the air gave 100 J, 5 J came out of the solid",
                "at the end the solid is molten to 25 % where it is least and to 50 % where it is most",
            ]
        );
    }

    #[test]
    fn a_search_names_a_value_on_the_side_that_holds() {
        // Four digits rounded to the nearest would be a fan that is too slow and a load that is too high.
        assert_eq!(bound(54.992_7, true), "55");
        assert_eq!(bound(0.900_493, false), "0.9004");
        assert_eq!(bound(135.187_7, true), "135.2");
        for exact in [0.5, 1.4, 0.0, 1.0e6] {
            assert_eq!(bound(exact, true), bound(exact, false));
        }
        let search = |name: &str, found: &str| {
            lines(&format!(
                r#"{{{NETWORK},"objective":{{"region":"face","value_k":324.999991,"position_m":null}},"{name}":{found}}}"#
            ))
        };
        assert_eq!(
            search(
                "design",
                r#"{"surface":"back","limit_k":325,"selected_htc_w_m2_k":54.9927,"status":"target-bracketed"}"#
            )[..2],
            [
                "wall `back` needs at least 55 W/(m²·K) of heat transfer to the air",
                "wall `face` on average is then 325.00 K (51.8 °C); it has to stay at or below 325.00 K: yes, just",
            ]
        );
        assert_eq!(
            search(
                "fan_speed_design",
                r#"{"temperature_limit_k":326,"selected_speed_ratio":0.5,"status":"minimum-feasible"}"#
            )[..2],
            [
                "the fan has to turn at 0.5 times the speed of its curve or faster, the least that the file allows",
                "wall `face` on average is then 325.00 K (51.8 °C); it has to stay at or below 326.00 K: yes, 1 K to spare",
            ]
        );
        for (failed, says) in [
            (
                r#"{"fraction":0.56}"#,
                "55.13 % of the air that goes in at node 0 may come back from node 3; a little more would be too much",
            ),
            (
                r#"{"fraction":0.55}"#,
                "55.14 % of the air that goes in at node 0 may come back from node 3; a little less would be too little",
            ),
            (
                "null",
                "55.13 % of the air that goes in at node 0 may come back from node 3, the most that the file allows",
            ),
        ] {
            let status = if failed == "null" {
                "both-bounds-feasible"
            } else {
                "target-bracketed"
            };
            let found = format!(
                r#"{{"supply_node":0,"return_node":3,"selected_fraction":0.551323,"temperature_limit_k":325,"failed_endpoint":{failed},"status":"{status}"}}"#
            );
            assert_eq!(search("recirculation_design", &found)[0], says);
        }
    }

    #[test]
    fn each_operating_case_is_held_against_its_own_limit() {
        let case = |name: &str, kelvin: f64, limit: f64| {
            format!(
                r#"{{"name":"{name}","temperature_limit_k":{limit},"result":{{"objective":{{"region":null,"value_k":{},"actual_maximum_k":{kelvin}}}}}}}"#,
                kelvin + 0.02
            )
        };
        let result = format!(
            r#"{{{NETWORK},"objective":{{"region":null,"value_k":301.7,"actual_maximum_k":301.68}},"resistance_design":{{
            "temperature_limit_k":303.18,"operating_envelope":{{"cases":[{},{}]}},
            "controls":[{{"branch":"main","multiplier":0.72,"selected_resistance_pa_s2_m6":801000}}],
            "fan_speed_control":{{"multiplier":1.138}}}}}}"#,
            case("usual", 301.68, 303.18),
            case("hot day", 303.2, 303.18),
        );
        assert_eq!(
            lines(&result)[..5],
            [
                "with the settings below, in each operating case:",
                "`usual`: the hottest point is 301.68 K (28.5 °C); it has to stay at or below 303.18 K: yes, 1.5 K to spare",
                "`hot day`: the hottest point is 303.20 K (30.1 °C); it has to stay at or below 303.18 K: no, that is 0.02 K too much",
                "flow resistance of `main`: 0.72 times the given one, 801000 Pa·s²/m⁶",
                "fan speed: 1.138 times the given one",
            ]
        );
    }

    #[test]
    fn varied_runs_say_how_many_keep_the_limit() {
        let result = r#"{"schema":"frankensim.cooling-network-uq.result.v1","status":"complete",
            "qoi":{"kind":"max_solid_temperature"},"samples_planned":32,"samples_evaluated":32,"mean_k":302.4902,
            "sampling_standard_error_k":0.20834,"empirical_bounds_k":[300.48,304.51],"temperature_limit_k":304,
            "empirical_probability_of_compliance":0.875}"#;
        assert_eq!(
            lines(result),
            [
                "the hottest point is 302.49 K (29.3 °C) on average over 32 runs, with a standard error of 0.2083 K",
                "the lowest run gives 300.48 K, the highest 304.51 K",
                "28 of 32 runs stay at or below the limit of 304.00 K",
                "the inputs vary as the file says; no error of the model itself is estimated",
            ]
        );
        let causes = r#"{"schema":"frankensim.cooling-network-uq.sensitivity.v1","samples_evaluated":768,
            "effects":[{"parameter":"air.density_kg_m3","total_order":-0.0006},
                {"parameter":"inlet[0].temperature_k","total_order":0.8432}]}"#;
        assert_eq!(
            lines(causes)[..2],
            [
                "`inlet[0].temperature_k` causes 84 % of the spread, together with the other inputs",
                "`air.density_kg_m3` causes less than 1 % of the spread, together with the other inputs",
            ]
        );
    }

    #[test]
    fn a_decision_is_only_told_when_it_was_made() {
        let result = |status: &str, decision: &str| {
            format!(
                r#"{{"schema":"frankensim.cooling-network-uq.compliance.v1","status":"{status}","checkpoint":null,
                "decision":"{decision}","qoi":{{"kind":"transient-sampled-peak"}},"samples_planned":2048,
                "samples_evaluated":36,"temperature_limit_k":303,"required_probability":0.95,"alpha":0.05,
                "empirical_probability_of_compliance":0.6944444444444444,
                "probability_confidence_sequence":[0.4415,0.9474]}}"#
            )
        };
        let no = lines(&result("decision-reached", "below-probability-target"));
        assert_eq!(
            no[0],
            "no, the chance that the peak stays at or below 303.00 K is less than 95 %; it is between 44.15 % and 94.74 % (95 % confidence)"
        );
        assert_eq!(
            no[1],
            "25 of 36 runs stay at or below the limit of 303.00 K"
        );
        assert_eq!(no[2], "36 runs were enough to say so");
        assert!(
            lines(&result("decision-reached", "meets-probability-target"))[0]
                .starts_with("yes, the chance")
        );
        assert!(
            lines(&result("inconclusive", "indeterminate"))[0]
                .starts_with("not decided yet whether the chance")
        );
        let stopped = r#"{"schema":"frankensim.cooling-network-uq.progress.v1","status":"budget-truncated",
            "termination":"sample-chunk","samples_planned":8,"samples_evaluated":3,"checkpoint":"first.uqcp"}"#;
        assert_eq!(
            lines(stopped),
            [
                "no answer yet: 3 of 8 runs are done; to go on, add --resume `first.uqcp` and a new --checkpoint file"
            ]
        );
    }

    #[test]
    fn listed_settings_and_component_powers_are_named_with_their_answers() {
        let result = r#"{"schema":"frankensim.cooling-network-uq.design.v1","status":"selected",
            "control":"workload-power-multiplier","selected_multiplier":0.75,"temperature_limit_k":301.5,
            "required_probability":0.9,"candidates":[
                {"multiplier":0.5,"samples_evaluated":0,"decision":"not-evaluated","empirical_probability_of_compliance":null},
                {"multiplier":0.75,"samples_evaluated":1000,"decision":"meets-probability-target","empirical_probability_of_compliance":0.956},
                {"multiplier":1,"samples_evaluated":64,"decision":"below-probability-target","empirical_probability_of_compliance":0.203125}]}"#;
        assert_eq!(
            lines(result)[..4],
            [
                "take 0.75 times the given heat: it has a chance of at least 90 % to stay at or below 301.50 K",
                "0.5 times the given heat: not run, no answer",
                "0.75 times the given heat: yes, 956 of 1000 runs stay at or below the limit",
                "1 times the given heat: no, 13 of 64 runs stay at or below the limit",
            ]
        );
        let powers = r#"{"schema":"frankensim.cooling-component-design.result.v1","status":"budget-exhausted",
            "reason":"evaluation budget exhausted","completed_priorities":1,"temperature_limit_k":301.5,
            "selected_sampled_peak_k":301.2,"cooling_result":{"objective":{"region":null,"value_k":300.5}},
            "selected":[{"component":"standby","interval":0,"max_power_w":3,"selected_power_w":3},
                {"component":"chip","interval":0,"max_power_w":24,"selected_power_w":15.0966}],
            "thermal_constraints":{"rows":[{"name":"chip-limit","sampled_peak_k":301.2,"sampled_peak_time_s":8,
                "temperature_limit_k":302}]}}"#;
        assert_eq!(
            lines(powers)[..5],
            [
                "stopped before the end: evaluation budget exhausted; 1 of 2 powers are settled, the others may be higher than here",
                "`standby`, interval 0: 3 W, the most that the file allows",
                "`chip`, interval 0: up to 15.09 W of 24 W",
                "the hottest point then reaches 301.20 K (28.1 °C); it has to stay at or below 301.50 K: yes, 0.3 K to spare",
                "`chip-limit` reaches 301.20 K (28.1 °C) at 8 s; it has to stay at or below 302.00 K: yes, 0.8 K to spare",
            ]
        );
    }
}
