//! What a finished run found, for the person who started it: the values of an assembly's probes or of
//! a cooling project's quantities, and the stored outcome of every requirement. `explain` adds what
//! each known error may be worth. A kitchen's run gives its bill and its findings, a shape search its last shape.
//!
//! Everything here is read from the artifacts that the run stored, so a run that is repeated or
//! resumed says the same. No outcome is decided here, and an undecided requirement is called that.

use std::fmt::Write as _;
use std::path::Path;

use fs_ledger::Ledger;

use crate::assembly_run::explain_assembly_run;
use crate::cli_output::{amount, escape_text, figure};
use crate::json_read::JsonValue;
use crate::solve::SolveRunId;
use crate::{CommandOutput, OutputMode, push_json_string};

/// The most lines of one kind that a terminal gets. `explain` has them all.
const MOST: usize = 12;

struct Probe {
    name: String,
    kind: String,
    unit: String,
    values: Vec<f64>,
}

/// One number of a cooling report.
struct Quantity {
    name: String,
    value: f64,
    unit: String,
    known_width: Option<f64>,
}

struct Requirement {
    id: String,
    probe: String,
    stat: String,
    unit: String,
    relation: String,
    limit: f64,
    nominal: f64,
    /// What has to stay free below the limit. An assembly states none.
    spare: f64,
    /// The stored distance to the limit, `spare` included.
    margin: f64,
    outcome: String,
    /// What the measured errors leave of the distance to the limit, as `RequirementReportItem` stores it.
    headroom: Option<f64>,
    /// Retained half-width of the cooling report, including only measured terms.
    known_width: Option<f64>,
    unmeasured: Vec<String>,
    /// The sources of error of this quantity: what each is about, and how much it may be worth.
    terms: Vec<(String, Option<f64>)>,
}

#[derive(Default)]
struct Answer {
    probes: Vec<Probe>,
    quantities: Vec<Quantity>,
    requirements: Vec<Requirement>,
    /// What each thermal joint of a cooling run costs, the largest step first.
    joints: Vec<String>,
    /// The requirements of the file that this run did not look at: the name, and the analysis that does.
    elsewhere: Vec<(String, &'static str)>,
}

/// Add the answer of an assembly run to its output, in text as the last lines. A run that stopped
/// before its probes were read has none.
pub(crate) fn add_assembly(
    out: &mut CommandOutput,
    ledger: &Ledger,
    ledger_path: &Path,
    run: &str,
    mode: OutputMode,
) {
    let answer = SolveRunId::parse_hex(run)
        .and_then(|run| explain_assembly_run(ledger, run).ok())
        .and_then(|e| {
            Answer::of_assembly(
                e.probe_series_json.as_deref()?,
                e.qoi_budget_json.as_deref(),
                &e.other_analyses,
            )
        });
    if let Some(answer) = answer {
        answer.append(out, ledger_path, run, mode);
    }
}

/// Add the answer of a cooling project's run, read from the engineering report that was just
/// exported to `report`.
pub(crate) fn add_cooling(
    out: &mut CommandOutput,
    report: &Path,
    ledger_path: &Path,
    run: &str,
    mode: OutputMode,
) {
    let answer = std::fs::read_to_string(report)
        .ok()
        .and_then(|text| Answer::of_cooling(&text));
    if let Some(answer) = answer {
        answer.append(out, ledger_path, run, mode);
    }
}

/// The end of `explain` for an assembly run, from the probe series and the error budget that it stored.
pub(crate) fn explained_assembly(
    probes: Option<&str>,
    budget: Option<&str>,
    others: &[(String, &'static str)],
) -> String {
    probes
        .and_then(|probes| Answer::of_assembly(probes, budget, others))
        .map_or_else(String::new, |answer| answer.explained())
}

/// The end of `explain` for a cooling project's run, from its engineering report.
pub(crate) fn explained_cooling(report: &str) -> String {
    Answer::of_cooling(report).map_or_else(String::new, |answer| answer.explained())
}

/// The same lines that `run` and `explain` print, in requirement order.
pub(crate) fn cooling_verdicts(report: &str) -> Option<Vec<String>> {
    Some(Answer::of_cooling(report)?.verdicts())
}

/// The end of a `kitchen-run` in text: what became of the food and the water, the month's bill, what is connected,
/// every finding, and what was not computed.
/// `file` is the report, which has all of it.
pub(crate) fn kitchen_result(report: &JsonValue, file: &str) -> String {
    let rows = |key: &str| {
        report
            .get(key)
            .and_then(JsonValue::as_array)
            .unwrap_or_default()
    };
    let mut lines = food_lines(report);
    if lines.len() > MOST {
        let more = lines.len() - MOST;
        lines.truncate(MOST);
        lines.push(format!(
            "and {more} more: `bill` and `recipe` in the report"
        ));
    }
    let total = report
        .path(&["bill", "month", "total_cost"])
        .and_then(JsonValue::as_f64);
    if let Some(total) = total {
        lines.push(format!("the month's bill is {total:.0} {}", money(report)));
    }
    let rated = report
        .path(&["demand", "connected_electric_kw"])
        .and_then(JsonValue::as_f64);
    if let Some(rated) = rated.filter(|rated| *rated > 0.0) {
        lines.push(format!(
            "all electric appliances together are rated at {}",
            amount(rated, "kW")
        ));
    }
    let used = |row: &JsonValue| row.f64_field("utilization").unwrap_or(0.0);
    let fullest = rows("circuits")
        .iter()
        .max_by(|a, b| used(a).total_cmp(&used(b)))
        .and_then(|row| {
            Some(format!(
                "the fullest circuit is `{}`: {} of the {} it may carry for hours",
                escape_text(row.str_field("circuit_id")?),
                amount(row.f64_field("connected_w")? / 1e3, "kW"),
                amount(row.f64_field("continuous_limit_w")? / 1e3, "kW")
            ))
        });
    lines.extend(fullest);
    lines.extend(rows("gas_headers").iter().filter_map(|row| {
        Some(format!(
            "gas line `{}`: burners of {} on a line for {}",
            escape_text(row.str_field("header_id")?),
            amount(row.f64_field("connected_firing_w")? / 1e3, "kW"),
            amount(row.f64_field("capacity_w")? / 1e3, "kW")
        ))
    }));
    let mut found = kitchen_lines(report);
    if rows("flags").is_empty() {
        let mut checked = String::from("the plan");
        for (key, name) in [
            ("circuits", ", the circuits"),
            ("gas_headers", ", the gas lines"),
            ("hoods", ", the hoods"),
        ] {
            if !rows(key).is_empty() {
                checked.push_str(name);
            }
        }
        if appliances(report).any(|(_, row)| row.get("draws").is_some()) {
            checked.push_str(", the rinse water");
        }
        found.push(format!(
            "the checks that ran found nothing wrong: {checked}"
        ));
    }
    if found.len() > MOST {
        let more = found.len() - MOST;
        found.truncate(MOST);
        found.push(format!("and {more} more: `flags` in the report"));
    }
    lines.append(&mut found);
    let missing: Vec<String> = rows("not_computed")
        .iter()
        .filter_map(JsonValue::as_str)
        .map(|row| {
            let name = row.split(": ").next().unwrap_or(row);
            escape_text(&name.replace('_', " ").replace('[', " of ").replace(']', ""))
        })
        .collect();
    if !missing.is_empty() {
        lines.push(format!(
            "not computed: {}; `not_computed` in the report says what each one needs",
            missing.join(", ")
        ));
    }
    lines.push(format!("every value: {}", escape_text(file)));
    let mut out = String::from("result\n");
    for line in lines {
        let _ = writeln!(out, "  {line}");
    }
    out
}

/// Add what a shape search found to its text, as the last lines: the figures of the report that the study stored.
/// `capped` is a search that was told on the command line how many steps to make.
pub(crate) fn add_shape_search(
    out: &mut CommandOutput,
    ledger_path: &Path,
    capped: bool,
    mode: OutputMode,
) {
    if matches!(mode, OutputMode::Json) {
        return;
    }
    let run = out
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("run="));
    let Some((run, report)) =
        run.and_then(|run| Some((run.to_owned(), shape_report(ledger_path, run)?)))
    else {
        return;
    };
    let ledger = escape_text(&ledger_path.to_string_lossy());
    out.stdout.push_str("result\n");
    for line in shape_lines(&report, capped, &run, &ledger) {
        let _ = writeln!(out.stdout, "  {line}");
    }
    let _ = writeln!(
        out.stdout,
        "  the figures behind it: frankensim report {run} {ledger}"
    );
}

/// The report of a search for a flat shape. Every other kind of study writes its own result.
fn shape_report(ledger: &Path, run: &str) -> Option<JsonValue> {
    const MOST: u64 = 16 * 1024 * 1024;
    let ledger = Ledger::open(ledger.to_str()?).ok()?;
    let read = |id: &str| {
        let id = fs_blake3::ContentHash::from_hex(id)?;
        let bytes = ledger.get_artifact_bounded(&id, MOST).ok()??;
        JsonValue::parse(std::str::from_utf8(&bytes).ok()?).ok()
    };
    let receipt = read(run.strip_prefix("study-")?)?;
    if receipt.str_field("driver") != Some("free-boundary-elasticity-study-v1") {
        return None;
    }
    read(receipt.str_field("report_json")?)
}

fn shape_lines(report: &JsonValue, capped: bool, run: &str, ledger: &str) -> Vec<String> {
    let number = |key: &str| report.f64_field(key);
    let mut lines = Vec::new();
    let [better, limit] = crate::study::limit_words(report);
    match (number("final_compliance_j"), better) {
        // The study's own grid makes thin members too stiff, so the estimate from finer grids comes first.
        (Some(joules), Some(better)) => lines.push(format!(
            "the last shape: {better} ({} on the study's own grid); it is the work of the load, a stiffer shape has less",
            amount(joules, "J")
        )),
        (Some(joules), None) => lines.push(format!(
            "the last shape: compliance {}, the work of its load; a stiffer shape has less",
            amount(joules, "J")
        )),
        (None, _) => lines.push("no shape was solved".to_owned()),
    }
    lines.extend(limit);
    if let Some(area) = number("final_material_area_m2") {
        let asked = number("volume_target_m2")
            .map(|asked| format!(", the file asks for {}", amount(asked, "m^2")))
            .unwrap_or_default();
        lines.push(format!("material: {}{asked}", amount(area, "m^2")));
    }
    let steps = format!(
        "{} of {} steps",
        figure(number("iterations_completed").unwrap_or(0.0)),
        figure(number("target_iterations").unwrap_or(0.0))
    );
    lines.push(match report.str_field("status").unwrap_or_default() {
        "completed" => format!("the search made {steps}; a better shape may exist"),
        "constraint-unmet" => format!(
            "the search made {steps}, and the shape still has the wrong amount of material; raise `:max-iterations` in the file and start the study again"
        ),
        // The time of all parts of a study counts together, so a resumed study cannot get more of it.
        "budget-exhausted" if !capped => format!(
            "not finished: the time that the file allows was used up after {steps}; raise its `:wall-time` and start the study again"
        ),
        "budget-exhausted" | "cancelled" | "running" => format!(
            "not finished: stopped after {steps}; to go on, as long as the `:wall-time` of the file lasts: frankensim study --resume {run} {ledger}"
        ),
        other => format!("not finished: stopped after {steps} ({})", escape_text(other)),
    });
    lines
}

/// How a kitchen's bill writes its currency.
fn money(report: &JsonValue) -> &str {
    match report
        .path(&["bill", "currency"])
        .and_then(JsonValue::as_str)
    {
        Some("USD") | None => "$",
        Some(other) => other,
    }
}

/// What became of a kitchen's bill from one of its reports to another.
pub(crate) fn bills(left: &str, right: &str) -> Option<String> {
    let read = |text: &str| {
        let report = JsonValue::parse(text.trim()).ok()?;
        let bill = report.path(&["bill", "month", "total_cost"])?.as_f64()?;
        Some((bill, money(&report).to_owned()))
    };
    let ((before, unit), (after, other)) = (read(left)?, read(right)?);
    let change = after - before;
    (unit == other).then(|| {
        if change.abs() < 0.5 {
            return format!("the month's bill stays at {after:.0} {unit}");
        }
        format!(
            "the month's bill goes from {before:.0} {unit} to {after:.0} {unit}, {:.0} {unit} {}",
            change.abs(),
            if change > 0.0 { "more" } else { "less" }
        )
    })
}

fn list<'a>(value: &'a JsonValue, path: &[&str]) -> &'a [JsonValue] {
    value
        .path(path)
        .and_then(JsonValue::as_array)
        .unwrap_or_default()
}

/// The appliances of each kind of day in a kitchen's bill, with the name of the day.
fn appliances(report: &JsonValue) -> impl Iterator<Item = (Option<&str>, &JsonValue)> {
    list(report, &["bill", "day_types"]).iter().flat_map(|day| {
        list(day, &["appliances"])
            .iter()
            .map(move |row| (day.str_field("day_type"), row))
    })
}

/// What became of the food and the water: a line for each batch of a recipe as it is served, and one for each
/// appliance and food of a day.
fn food_lines(report: &JsonValue) -> Vec<String> {
    let mut lines: Vec<String> = list(report, &["recipe", "batches"])
        .iter()
        .filter_map(served)
        .collect();
    let several = list(report, &["bill", "day_types"]).len() > 1;
    for (day, row) in appliances(report) {
        let day = day
            .filter(|_| several)
            .map(|day| format!("on `{}` days ", escape_text(day)))
            .unwrap_or_default();
        lines.extend(handled(row).iter().map(|line| format!("{day}{line}")));
    }
    lines
}

/// A temperature in both scales that kitchens use.
fn warmth(kelvin: f64) -> String {
    let celsius = kelvin - 273.15;
    format!("{celsius:.1} °C ({:.1} °F)", celsius * 1.8 + 32.0)
}

/// `4 plates`, `1 plate`, and `3 of 4 plates` when the day ended before the others were done.
fn many(done: usize, all: usize, one: &str, more: &str) -> String {
    let name = if all == 1 { one } else { more };
    if done == all {
        format!("{all} {name}")
    } else {
        format!("{done} of {all} {name}")
    }
}

/// How a batch of a recipe reaches the plate.
fn served(batch: &JsonValue) -> Option<String> {
    let dish = batch.get("served")?;
    let share = dish
        .f64_field("yield_fraction")
        .map(|share| format!(", {:.0} % of what went in", share * 100.0))
        .unwrap_or_default();
    Some(format!(
        "batch `{}` is served after {}: {} on average, {} in the middle, {}{share}; no measured recipe to compare with",
        escape_text(batch.str_field("batch_id")?),
        lasting(dish.f64_field("took_s")?),
        warmth(dish.f64_field("mean_k")?),
        warmth(dish.f64_field("core_k")?),
        amount(dish.f64_field("weight_kg")?, "kg"),
    ))
}

/// A length of time to the minute.
fn lasting(seconds: f64) -> String {
    let minutes = (seconds / 60.0).round();
    if seconds < 90.0 {
        format!("{seconds:.0} s")
    } else if minutes < 120.0 {
        format!("{minutes:.0} min")
    } else {
        format!(
            "{:.0} h {:.0} min",
            (minutes / 60.0).floor(),
            minutes % 60.0
        )
    }
}

/// The readings `key` that the rows have.
fn readings<'a>(rows: &'a [&JsonValue], key: &'a str) -> impl Iterator<Item = f64> + 'a {
    rows.iter().filter_map(move |row| row.f64_field(key))
}

/// What an appliance's day did to its water or food, each number for one unit of the appliance.
fn handled(row: &JsonValue) -> Vec<String> {
    let Some(id) = row.str_field("fixture_id") else {
        return Vec::new();
    };
    let units = row.f64_field("units").unwrap_or(1.0);
    let each = if units > 1.0 {
        format!(", each of {units:.0}")
    } else {
        String::new()
    };
    let mut said = Vec::new();
    said.extend(row.get("draws").and_then(rinses));
    said.extend(kettle(list(row, &["batches"])));
    for (key, one, more) in [
        ("held", "plate", "plates"),
        ("cooked", "load", "loads"),
        ("reheated", "load", "loads"),
    ] {
        let loads = list(row, &[key]);
        let mut foods = Vec::new();
        for food in loads.iter().filter_map(|load| load.str_field("food")) {
            if !foods.contains(&food) {
                foods.push(food);
            }
        }
        for food in foods {
            let same: Vec<&JsonValue> = loads
                .iter()
                .filter(|load| load.str_field("food") == Some(food))
                .collect();
            said.extend(plates(food, &same, (one, more)));
        }
    }
    let id = escape_text(id);
    said.iter()
        .map(|line| format!("`{id}`{each}: {line}"))
        .collect()
}

fn rinses(draws: &JsonValue) -> Option<String> {
    let coldest = warmth(draws.f64_field("coldest_out_k")?);
    let count = draws.f64_field("count")?;
    let below = draws.f64_field("below_180f")?;
    let below = if below > 0.0 {
        format!("{below:.0}")
    } else {
        "none".to_owned()
    };
    Some(format!(
        "{count:.0} rinses, {below} below 180 °F, the coldest {coldest}"
    ))
}

fn kettle(batches: &[JsonValue]) -> Option<String> {
    let out: Vec<&JsonValue> = batches
        .iter()
        .filter(|batch| batch.f64_field("out_k").is_some())
        .collect();
    let coldest = readings(&out, "out_k").reduce(f64::min)?;
    let mut line = format!(
        "{}, taken out at {} or more",
        many(out.len(), batches.len(), "batch", "batches"),
        warmth(coldest)
    );
    if let Some(slowest) = readings(&out, "heat_up_s").reduce(f64::max) {
        let _ = write!(line, ", hot after {} at the latest", lasting(slowest));
    }
    let cold = out.len() - readings(&out, "heat_up_s").count();
    if cold > 0 {
        let _ = write!(line, "; {cold} taken out before it was hot");
    }
    Some(line)
}

/// The loads of one food. A plate and a cooked load are read in their middle; what a microwave oven heated, on
/// average and at its coldest spot.
fn plates(food: &str, loads: &[&JsonValue], (one, more): (&str, &str)) -> Option<String> {
    let (key, place) = if loads[0].get("mean_k").is_some() {
        ("mean_k", "on average")
    } else {
        ("centre_k", "in the middle")
    };
    let coldest = readings(loads, key).reduce(f64::min)?;
    let mut line = format!(
        "{} of {}, {} or more {place}",
        many(readings(loads, key).count(), loads.len(), one, more),
        escape_text(food),
        warmth(coldest)
    );
    if let Some(spot) = readings(loads, "coldest_k").reduce(f64::min) {
        let _ = write!(line, ", the coldest spot {}", warmth(spot));
        let short = loads
            .iter()
            .filter(|load| {
                load.f64_field("coldest_k").is_some()
                    && load.f64_field("coldest_at_165f_after_s").is_none()
            })
            .count();
        if short > 0 {
            let _ = write!(line, "; in {short} a spot never reached 165 °F");
        }
    }
    // Less than half a percent would read as none at all.
    if let Some(lost) = readings(loads, "water_lost")
        .reduce(f64::max)
        .filter(|lost| *lost >= 0.005)
    {
        let _ = write!(line, "; up to {:.0} % of its water lost", lost * 100.0);
    }
    if let Some(gap) = loads.iter().find_map(|load| load.str_field("known_gap")) {
        let gap = gap.split(" here: ").next().unwrap_or(gap);
        let _ = write!(line, "; in this model: {}", escape_text(gap));
    }
    Some(line)
}

/// The lines of a kitchen's bill, and what `kitchen-run` found wrong.
pub(crate) fn kitchen_lines(report: &JsonValue) -> Vec<String> {
    let rows = |path: &[&str]| {
        report
            .path(path)
            .and_then(JsonValue::as_array)
            .unwrap_or_default()
    };
    let money = money(report);
    let mut lines: Vec<String> = rows(&["bill", "lines"])
        .iter()
        .filter_map(|row| {
            let amount = row.f64_field("amount")?;
            (amount > 0.0).then_some(format!(
                "{}: {:.0} {} at {} {money} make {amount:.0} {money}",
                row.str_field("line")?,
                row.f64_field("quantity")?,
                row.str_field("unit")?,
                row.f64_field("rate")?,
            ))
        })
        .collect();
    lines.extend(rows(&["flags"]).iter().filter_map(|flag| {
        Some(format!(
            "found: {}",
            finding(flag.str_field("code")?, flag.str_field("subject")?)
        ))
    }));
    lines
}

/// One finding of a kitchen's report as a sentence. `subject` names the things it is about, with `|` between them.
fn finding(code: &str, subject: &str) -> String {
    let subject = escape_text(subject);
    let mut parts = subject.split('|');
    let one = parts.next().unwrap_or("");
    let two = parts.next().unwrap_or(one);
    match code {
        "FIXTURE_OUTSIDE_ROOM" => format!("`{one}` stands outside the room"),
        "FIXTURES_OVERLAP" => format!("`{one}` and `{two}` stand in the same place"),
        "AISLE_BELOW_MINIMUM" => {
            format!("the aisle between `{one}` and `{two}` is narrower than the smallest allowed")
        }
        "NEC_CONTINUOUS_LOAD_EXCEEDED" => {
            format!("circuit `{one}` carries more than 80 % of its breaker for hours (NEC)")
        }
        "POWERED_FIXTURE_WITHOUT_CIRCUIT" => {
            format!("`{one}` needs electricity and is on no circuit")
        }
        "SERVICE_CAPACITY_EXCEEDED" => {
            "the building's electrical service is too small for this kitchen".to_owned()
        }
        "GAS_FIXTURE_WITHOUT_HEADER" => {
            format!("`{one}` burns gas and is on no gas line, so no line counts it")
        }
        "GAS_HEADER_CAPACITY_EXCEEDED" => {
            format!("gas line `{one}` is too small for the burners on it")
        }
        "TYPE1_APPLIANCE_UNHOODED" => {
            format!("`{one}` needs a grease hood and stands under none")
        }
        "IMC_CANOPY_OVERHANG_SHORT" => {
            format!("the hood does not reach 152 mm past `{two}` (IMC 507.4.1)")
        }
        "NEGATIVE_PRESSURE_BACKDRAFT" => {
            format!("hood `{one}` lowers the room's pressure so far that flue gas can come back")
        }
        "INSTALLED_EXHAUST_BELOW_CAPTURE" => {
            format!("hood `{one}` draws less air than catching the fumes takes")
        }
        "CODE_FLOOR_ABOVE_CAPTURE" => {
            format!("hood `{one}`: the code asks for more air than catching the fumes takes")
        }
        "HOOD_FAN_BELOW_REQUIREMENT" | "HOOD_FAN_BELOW_DCKV_REQUIREMENT" => {
            format!("the fan of hood `{one}` moves less air than it has to")
        }
        "COLD_ROOM_SHORT_AT_HOTTEST_HOUR" => {
            format!("the refrigeration of `{one}` is too small in the hottest hour")
        }
        "COLD_ROOM_ABOVE_HOLD_LIMIT_ON_PLANNED_DAY" => {
            format!("`{one}` gets warmer than its limit on the planned day")
        }
        "COOLING_FAILS_TWO_STAGE_RULE" | "COOLING_BATCH_FAILS_TWO_STAGE_RULE" => {
            format!("`{one}` cools too slowly for the two-stage cooling rule")
        }
        "COOLING_BATCH_OVER_CAPACITY" => format!("batch `{one}` is too much for its cooler"),
        "HOT_HOLD_FALLS_BELOW_LIMIT" => {
            format!("`{one}` falls below the lowest holding temperature")
        }
        "HOT_RINSE_BELOW_180F" => format!(
            "rinse water leaves `{one}` below 180 °F, too cold for most hot-water dishwashers (FDA Food Code 4-501.112)"
        ),
        "FRYER_OIL_PASSES_DISCARD_LIMIT_IN_ONE_DAY" => {
            format!("the oil of `{one}` is past its discard limit within one day")
        }
        "RUSH_TICKET_UNFINISHED" => format!("order `{one}` is not finished"),
        "RUSH_P90_OVER_TARGET" => {
            format!("from {one} on, more than one order in ten takes longer than the target")
        }
        "HOOD_BACK_PANEL_ASSUMED" => {
            format!("the air of hood `{one}` is enough only with a panel behind the appliances")
        }
        "INDOOR_HEAT_RULE_APPLIES" => {
            format!("station `{one}` gets so warm that the indoor heat rule applies")
        }
        "HIGH_RADIANT_HEAT_AREA" => {
            format!("at station `{one}` hot surfaces add much to the heat of the air")
        }
        "INDOOR_HEAT_CONTROL_MEASURES_REQUIRED" => {
            format!("station `{one}` gets so warm that the indoor heat rule asks for measures")
        }
        "FIXTURE_NOT_IN_BILL" => format!("the bill leaves out `{one}`"),
        "DEMAND_HORIZON_UNDER_15_MIN" => {
            "the duty profile is shorter than the 15 minutes of a demand meter".to_owned()
        }
        "RECIPE_BREAD_BAKES_LATE_AND_DRIES_OUT" => {
            format!("batch `{one}`: bread bakes later and dries more here than measured loaves do")
        }
        _ => format!("{code}, {subject}"),
    }
}

/// What a term of an error budget is about.
pub(crate) fn error_of(kind: &str) -> &str {
    match kind {
        "roundoff" => "rounding",
        "solver-algebraic" => "the equation solver",
        "discretization" => "the mesh and the time steps",
        "geometry" => "the sizes of the parts",
        "parameters" => "the material's numbers",
        "boundary-conditions" => "the given temperatures, flows and loads",
        "model-form" => "the physical model",
        "joint-variation" => "the combined effect of the input ranges",
        "measurement" => "the measurement",
        other => other,
    }
}

fn term(row: &JsonValue) -> Option<(String, Option<f64>)> {
    Some((row.str_field("kind")?.to_owned(), row.f64_field("value")))
}

/// How a report's name of a unit is written behind a number.
pub(crate) fn symbol(unit: &str) -> &str {
    match unit {
        "kelvin" => "K",
        "pascal" => "Pa",
        "watt" => "W",
        other => other,
    }
}

/// A difference of two values. Two decimals, as for a temperature itself, would hide a small one.
pub(crate) fn gap(value: f64, unit: &str) -> String {
    match symbol(unit) {
        "K" => format!("{} K", figure(value)),
        unit => amount(value, unit),
    }
}

/// One line for every thermal joint of a cooling report, the largest temperature step first.
fn joint_lines(report: &JsonValue) -> Vec<String> {
    let mut joints: Vec<(&str, f64, f64, bool)> = list(report, &["joints"])
        .iter()
        .filter_map(|row| {
            Some((
                row.str_field("name")?,
                row.f64_field("mean_step_k")?.abs(),
                row.f64_field("heat_a_to_b_w")?.abs(),
                matches!(row.get("at_the_end"), Some(JsonValue::Bool(true))),
            ))
        })
        .collect();
    joints.sort_by(|left, right| right.1.total_cmp(&left.1));
    joints
        .iter()
        .map(|(name, step, heat, at_the_end)| {
            format!(
                "joint {}: {} between its two faces, with {} through it{}",
                escape_text(name),
                gap(*step, "K"),
                amount(*heat, "W"),
                if *at_the_end {
                    ", at the end of the run"
                } else {
                    ""
                }
            )
        })
        .collect()
}

impl Probe {
    fn read(row: &JsonValue) -> Option<Self> {
        let word = |key: &str| row.str_field(key).map(str::to_owned);
        Some(Self {
            name: word("name")?,
            kind: word("kind")?,
            unit: word("unit")?,
            values: row
                .get("values")?
                .as_array()?
                .iter()
                .filter_map(JsonValue::as_f64)
                .collect(),
        })
    }

    fn low(&self) -> f64 {
        self.values.iter().copied().fold(f64::INFINITY, f64::min)
    }

    fn high(&self) -> f64 {
        self.values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// `None` for a row that is about the solver and not about the machine.
    fn line(&self) -> Option<String> {
        let last = self.values.last()?;
        let say = |value: f64| amount(value, &self.unit);
        let several = |what: &str| {
            let shown = self.values.iter().take(MOST).map(|v| say(*v));
            let more = if self.values.len() > MOST {
                format!(" and {} more", self.values.len() - MOST)
            } else {
                String::new()
            };
            format!("{what}: {}{more}", shown.collect::<Vec<_>>().join(", "))
        };
        Some(match self.name.as_str() {
            "stationary.residual_norm" | "modal.natural_rad_s" => return None,
            "modal.frequency_hz" => several("natural frequencies"),
            "modal.damping_ratio" => several("their damping ratios"),
            "harmonic.transfer_magnitude" => format!(
                "largest transfer magnitude: {}, of {} frequencies",
                say(self.high()),
                self.values.len()
            ),
            name => {
                let name = name.strip_prefix("stationary.state.").unwrap_or(name);
                let what = match self.kind.as_str() {
                    kind @ ("microphone" | "thermocouple") => format!("{name} ({kind})"),
                    _ => name.to_owned(),
                };
                if self.values.len() == 1 {
                    format!("{what}: {}", say(*last))
                } else {
                    format!(
                        "{what}: {} at the end, between {} and {} over the run",
                        say(*last),
                        say(self.low()),
                        say(self.high())
                    )
                }
            }
        })
    }
}

impl Requirement {
    fn read(row: &JsonValue) -> Option<Self> {
        let word = |key: &str| row.str_field(key).map(str::to_owned);
        let terms: Vec<_> = row
            .get("terms")
            .and_then(JsonValue::as_array)
            .unwrap_or_default()
            .iter()
            .filter_map(term)
            .collect();
        let known_width = fs_evidence::uncertainty::sum_known_half_widths(
            terms.iter().map(|(_, value)| value.unwrap_or(f64::NAN)),
        );
        Some(Self {
            id: word("id")?,
            probe: word("probe")?,
            stat: word("stat")?,
            unit: word("unit")?,
            relation: word("relation")?,
            limit: row.f64_field("limit")?,
            nominal: row.f64_field("nominal")?,
            spare: 0.0,
            known_width,
            margin: row.f64_field("nominal_margin")?,
            outcome: word("outcome")?,
            headroom: row.f64_field("decision_headroom"),
            unmeasured: unmeasured(row)?,
            terms,
        })
    }

    /// A row of a cooling report: an upper limit on one quantity in one region. The report keeps the
    /// `terms` of all quantities together.
    fn read_cooling(
        row: &JsonValue,
        quantities: &[Quantity],
        terms: &[JsonValue],
        boundary: Option<&str>,
    ) -> Option<Self> {
        let probe = row.str_field("qoi")?;
        let of = quantities.iter().find(|q| q.name == probe)?;
        let spare = row.f64_field("required_margin")?;
        // The two kinds of run name the same outcomes differently.
        let outcome = match row.str_field("outcome")? {
            "satisfied" => "pass",
            "violated" => "fail",
            other => other,
        };
        Some(Self {
            id: row.str_field("region")?.to_owned(),
            probe: probe.to_owned(),
            stat: String::new(),
            unit: of.unit.clone(),
            relation: "at-most".to_owned(),
            limit: row.f64_field("effective_limit")?,
            nominal: of.value,
            spare,
            known_width: of.known_width,
            margin: row.f64_field("nominal_margin")?,
            outcome: outcome.to_owned(),
            headroom: row.f64_field("decision_headroom"),
            unmeasured: unmeasured(row)?,
            terms: terms
                .iter()
                .filter(|term| term.str_field("qoi") == Some(probe))
                .filter_map(term)
                .map(|(kind, value)| {
                    if kind == "boundary-conditions"
                        && value.is_some()
                        && let Some(note) = boundary
                    {
                        (escape_text(note), value)
                    } else {
                        (kind, value)
                    }
                })
                .collect(),
        })
    }

    /// What each known error may be worth, the largest first, and what nobody measured.
    fn errors(&self) -> Vec<String> {
        let mut known: Vec<(&str, f64)> = self
            .terms
            .iter()
            .filter_map(|(kind, value)| Some((error_of(kind), (*value)?)))
            .collect();
        known.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut lines = Vec::new();
        if !known.is_empty() {
            let sum: f64 = known.iter().map(|(_, value)| value).sum();
            lines.push(format!(
                "the known errors, each at its largest, add up to {}:",
                gap(sum, &self.unit)
            ));
            lines.extend(
                known
                    .iter()
                    .map(|(what, value)| format!("  {} from {what}", gap(*value, &self.unit))),
            );
        }
        let unknown = self.terms.iter().filter(|(_, value)| value.is_none());
        lines.extend(unknown.map(|(kind, _)| format!("nobody measured: {}", error_of(kind))));
        lines
    }

    fn line(&self) -> String {
        let say = |value: f64| amount(value, symbol(&self.unit));
        let apart = |value: f64| gap(value, &self.unit);
        let left = self.margin - self.spare;
        let relation = self.relation.replace('-', " ");
        let answer = match self.outcome.as_str() {
            "pass" => match self.known_width {
                Some(width) => format!(
                    "yes, {} remain after allowing for the known errors",
                    apart(left - width)
                ),
                None => format!("yes, {} are left", apart(left)),
            },
            "fail" if left < 0.0 && self.spare > 0.0 => {
                format!(
                    "no, the shortfall including the required margin is {}",
                    apart(-left)
                )
            }
            "fail" if left < 0.0 => {
                let wrong = if self.relation == "at-least" {
                    "too little"
                } else {
                    "too much"
                };
                format!("no, it is {} {wrong}", apart(-left))
            }
            "fail" => "no, the required margin is not there".to_owned(),
            _ if self.unmeasured.is_empty() => {
                "not decided, the known errors reach across the limit".to_owned()
            }
            _ => {
                let mut words = format!(
                    "not decided, nobody measured the error of {}",
                    self.unmeasured
                        .iter()
                        .map(|kind| error_of(kind))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                let turns = |headroom| fs_report::unmeasured_to_overturn(left, headroom);
                if let Some(room) = self.headroom.and_then(turns) {
                    // Beyond the limit the errors would have to help.
                    let nominal = if left < 0.0 { "no" } else { "yes" };
                    let which = if self.unmeasured.len() == 1 {
                        "that error is"
                    } else {
                        "those errors are together"
                    };
                    let room = apart(room);
                    let _ = write!(
                        words,
                        "; the answer is {nominal} unless {which} more than {room}"
                    );
                }
                words
            }
        };
        let spare = if self.spare > 0.0 {
            format!(" with {} to spare", apart(self.spare))
        } else {
            String::new()
        };
        let mut line = format!(
            "{}: {} {}, {relation} {}{spare}: {answer}",
            escape_text(&self.id),
            escape_text(&measured(&self.stat, &self.probe)),
            say(self.nominal),
            say(self.limit)
        );
        // A temperature *difference* can also carry kelvin. Convert only
        // the absolute maximum and its absolute limit.
        if self.stat.is_empty() && self.probe == "temperature-max" && symbol(&self.unit) == "K" {
            let _ = write!(
                line,
                ". The hottest point is {:.2} °C and the limit is {:.2} °C",
                self.nominal - 273.15,
                self.limit - 273.15
            );
        }
        if let Some(width) = self.known_width {
            let _ = write!(line, ". Known errors total {}", apart(width));
            let largest = self
                .terms
                .iter()
                .filter_map(|(kind, v)| Some((kind, (*v)?)))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((kind, size)) = largest
                && size > 0.0
                && size <= width
            {
                let _ = write!(
                    line,
                    ". The largest is {} from {} ({:.0}%)",
                    apart(size),
                    error_of(kind),
                    100.0 * (size / width)
                );
            }
        }
        line
    }
}

/// A probe with the statistic that was taken of it. The final value is meant where nothing is said.
pub(crate) fn measured(stat: &str, probe: &str) -> String {
    match stat {
        "max" => format!("highest {probe}"),
        "min" => format!("lowest {probe}"),
        "beat-frequency" => format!("beat frequency of {probe}"),
        "peak-to-peak" => format!("peak to peak {probe}"),
        _ => probe.to_owned(),
    }
}

/// The requirements of a stored error budget as sentences; `name` turns an id into what the reader
/// called it.
pub(crate) fn requirement_lines(budget: &JsonValue, name: impl Fn(&str) -> String) -> Vec<String> {
    let rows = budget.get("requirements").and_then(JsonValue::as_array);
    rows.unwrap_or_default()
        .iter()
        .filter_map(Requirement::read)
        .map(|mut row| {
            row.id = name(&row.id);
            row.line()
        })
        .collect()
}

fn unmeasured(row: &JsonValue) -> Option<Vec<String>> {
    let terms = row.get("unmeasured_terms")?.as_array()?;
    Some(
        terms
            .iter()
            .filter_map(|term| term.as_str().map(str::to_owned))
            .collect(),
    )
}

impl Answer {
    /// `others` are the requirements that belong to another analysis. One without a named analysis is
    /// answered by this run all the same when the run has its probe.
    fn of_assembly(
        probes: &str,
        budget: Option<&str>,
        others: &[(String, &'static str)],
    ) -> Option<Self> {
        let probes = JsonValue::parse(probes).ok()?;
        let budget = budget.and_then(|text| JsonValue::parse(text).ok());
        let requirements = budget
            .as_ref()
            .and_then(|b| b.get("requirements")?.as_array())
            .unwrap_or_default();
        Some(Self {
            elsewhere: others
                .iter()
                .filter(|(id, _)| requirements.iter().all(|r| r.str_field("id") != Some(id)))
                .cloned()
                .collect(),
            probes: probes
                .get("probes")?
                .as_array()?
                .iter()
                .filter_map(Probe::read)
                .collect(),
            requirements: requirements.iter().filter_map(Requirement::read).collect(),
            ..Self::default()
        })
    }

    fn of_cooling(report: &str) -> Option<Self> {
        let report = JsonValue::parse(report).ok()?;
        let quantities: Vec<Quantity> = report
            .get("qois")?
            .as_array()?
            .iter()
            .filter_map(|row| {
                Some(Quantity {
                    name: row.str_field("name")?.to_owned(),
                    value: row.f64_field("value")?,
                    unit: row.str_field("unit")?.to_owned(),
                    known_width: row
                        .f64_field("total_budget")
                        .or_else(|| row.f64_field("known_half_width")),
                })
            })
            .collect();
        let terms = report.get("budget_terms").and_then(JsonValue::as_array);
        let boundary = report
            .get("budget_attribution")
            .and_then(JsonValue::as_array)
            .and_then(|items| {
                items.iter().find(|entry| {
                    entry.str_field("group") == Some("source:boundary-conditions")
                        && entry.str_field("state") == Some("known")
                })
            })
            .and_then(|entry| entry.str_field("reason"))
            .filter(|note| !note.is_empty());
        let requirements = report
            .get("requirements")?
            .as_array()?
            .iter()
            .filter_map(|row| {
                Requirement::read_cooling(row, &quantities, terms.unwrap_or_default(), boundary)
            })
            .collect();
        Some(Self {
            quantities,
            requirements,
            joints: joint_lines(&report),
            ..Self::default()
        })
    }

    fn append(&self, out: &mut CommandOutput, ledger_path: &Path, run: &str, mode: OutputMode) {
        match mode {
            OutputMode::Json => {
                if let Some(record) = out.stdout.strip_suffix("}\n") {
                    out.stdout = format!("{record}{}}}\n", self.json());
                }
            }
            OutputMode::Text => {
                out.stdout.push_str("result\n");
                let lines = self.values(MOST).into_iter().chain(self.verdicts());
                let lines = lines.chain(self.joints.iter().take(MOST).cloned());
                for line in lines.chain(self.not_looked_at()) {
                    let _ = writeln!(out.stdout, "  {line}");
                }
                let _ = writeln!(
                    out.stdout,
                    "  the figures behind it: frankensim explain {run} {}",
                    escape_text(&ledger_path.to_string_lossy())
                );
            }
        }
    }

    /// Every value, every verdict, and what stands behind each verdict.
    fn explained(&self) -> String {
        let mut out = String::from("result\n");
        for line in self.values(usize::MAX) {
            let _ = writeln!(out, "  {line}");
        }
        let mut before = None;
        for (requirement, line) in self.requirements.iter().zip(self.verdicts()) {
            let _ = writeln!(out, "  {line}");
            // Two limits on one quantity share its errors.
            let of = Some((&requirement.probe, &requirement.stat));
            if before != of {
                for line in requirement.errors() {
                    let _ = writeln!(out, "    {line}");
                }
            }
            before = of;
        }
        for line in self.joints.iter().cloned().chain(self.not_looked_at()) {
            let _ = writeln!(out, "  {line}");
        }
        out
    }

    fn not_looked_at(&self) -> impl Iterator<Item = String> + '_ {
        self.elsewhere.iter().map(|(id, analysis)| {
            let id = escape_text(id);
            format!("{id}: not looked at in this run; `--analysis {analysis}` answers it")
        })
    }

    fn verdicts(&self) -> Vec<String> {
        let line = |r: &Requirement| {
            let mut line = r.line();
            if let Some(by) = self.still_nearing(r) {
                let how = if r.stat == "max" { "rising" } else { "falling" };
                let by = gap(by, &r.unit);
                let _ = write!(
                    line,
                    ". It was still {how} when the run ended, by {by} in the last tenth, so a longer run can break the limit"
                );
            }
            line
        };
        self.requirements.iter().map(line).collect()
    }

    /// How far a value that keeps its limit came nearer to it in the last tenth of the run, when it was
    /// nearest at the very end. `None` below a hundredth of the room left: at that pace the limit is more
    /// than ten runs away.
    fn still_nearing(&self, r: &Requirement) -> Option<f64> {
        let toward = match (r.stat.as_str(), r.relation.as_str()) {
            ("max", "at-most") => 1.0,
            ("min", "at-least") => -1.0,
            _ => return None,
        };
        let probe = self.probes.iter().find(|p| p.name == r.probe)?;
        if !matches!(
            probe.kind.as_str(),
            "field-quantity" | "thermocouple" | "microphone"
        ) {
            return None;
        }
        let (last, before) = probe.values.split_last()?;
        let nearer = |v: &f64| toward * (last - v);
        let tenth = (probe.values.len() / 10).max(1);
        let by = nearer(before.get(before.len().checked_sub(tenth)?)?);
        let left = r.margin - r.spare;
        (left > 0.0 && by > 0.01 * left && before.iter().all(|v| nearer(v) > 0.0)).then_some(by)
    }

    /// The values that no requirement repeats, at most `most` of them.
    fn values(&self, most: usize) -> Vec<String> {
        let mut lines: Vec<String> = self.probes.iter().filter_map(Probe::line).collect();
        // A quantity with a requirement stands in the line of that requirement.
        lines.extend(
            self.quantities
                .iter()
                .filter(|q| self.requirements.iter().all(|r| r.probe != q.name))
                .map(|q| {
                    let value = amount(q.value, symbol(&q.unit));
                    format!("{}: {value}", escape_text(&q.name))
                }),
        );
        if lines.len() > most {
            let more = lines.len() - most;
            lines.truncate(most);
            lines.push(format!("and {more} more values"));
        }
        if lines.is_empty() && self.requirements.is_empty() && self.elsewhere.is_empty() {
            lines.push("the file asks for no value, so there is nothing to report".to_owned());
        }
        lines
    }

    /// `,"probes":[...],"requirements":[...]` without the samples; a cooling run has `qois`.
    /// Requirements of another analysis follow as `requirements_not_run`, when the file has any.
    fn json(&self) -> String {
        let text = |value: &str| {
            let mut out = String::new();
            push_json_string(&mut out, value);
            out
        };
        let probes = self.probes.iter().filter_map(|p| {
            let last = p.values.last()?;
            Some(format!(
                "{{\"name\":{},\"kind\":{},\"unit\":{},\"count\":{},\"final\":{last:?},\"lowest\":{:?},\"highest\":{:?}}}",
                text(&p.name),
                text(&p.kind),
                text(&p.unit),
                p.values.len(),
                p.low(),
                p.high()
            ))
        });
        let requirements = self.requirements.iter().map(|r| {
            let unmeasured = r.unmeasured.iter().map(|term| text(term));
            format!(
                "{{\"id\":{},\"probe\":{},\"stat\":{},\"unit\":{},\"relation\":{},\"limit\":{:?},\"nominal\":{:?},\"required_margin\":{:?},\"nominal_margin\":{:?},\"outcome\":{},\"unmeasured_terms\":[{}]}}",
                text(&r.id),
                text(&r.probe),
                text(&r.stat),
                text(&r.unit),
                text(&r.relation),
                r.limit,
                r.nominal,
                r.spare,
                r.margin,
                text(&r.outcome),
                unmeasured.collect::<Vec<_>>().join(",")
            )
        });
        let quantities = self.quantities.iter().map(|q| {
            format!(
                "{{\"name\":{},\"value\":{:?},\"unit\":{}}}",
                text(&q.name),
                q.value,
                text(&q.unit)
            )
        });
        let (key, values) = if self.quantities.is_empty() {
            ("probes", probes.collect::<Vec<_>>())
        } else {
            ("qois", quantities.collect::<Vec<_>>())
        };
        let mut rows = format!(
            ",\"{key}\":[{}],\"requirements\":[{}]",
            values.join(","),
            requirements.collect::<Vec<_>>().join(",")
        );
        if !self.elsewhere.is_empty() {
            let left = self.elsewhere.iter().map(|(id, analysis)| {
                format!("{{\"id\":{},\"analysis\":\"{analysis}\"}}", text(id))
            });
            let left = left.collect::<Vec<_>>().join(",");
            let _ = write!(rows, ",\"requirements_not_run\":[{left}]");
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer(probes: &str, requirements: &str) -> Answer {
        let answer = Answer::of_assembly(
            &format!("{{\"probes\":[{probes}]}}"),
            Some(&format!("{{\"requirements\":[{requirements}]}}")),
            &[],
        )
        .expect("stored rows");
        JsonValue::parse(&format!("{{\"a\":1{}}}", answer.json())).expect("the rows are JSON");
        answer
    }

    fn requirement(margin: f64, outcome: &str, headroom: &str, unmeasured: &str) -> String {
        format!(
            "{{\"id\":\"quiet\",\"probe\":\"mb\",\"stat\":\"max\",\"unit\":\"Pa\",\"relation\":\"at-most\",\"limit\":100.0,\"nominal\":{:?},\"nominal_margin\":{margin:?},\"outcome\":{outcome:?},\"decision_headroom\":{headroom},\"unmeasured_terms\":[{unmeasured}]}}",
            100.0 - margin
        )
    }

    fn lines(answer: &Answer) -> Vec<String> {
        let mut lines = answer.values(MOST);
        lines.extend(answer.verdicts());
        lines
    }

    const MICROPHONE: &str = "{\"name\":\"mb\",\"kind\":\"microphone\",\"unit\":\"Pa\",\"count\":3,\"final\":-18.9,\"peak\":83.4,\"values\":[0.0,83.4,-18.9]}";

    #[test]
    fn a_probe_shows_its_end_and_its_range_and_the_solver_rows_stay_out() {
        let steady = "{\"name\":\"stationary.residual_norm\",\"kind\":\"stationary-equilibrium\",\"unit\":\"SI\",\"values\":[0.0]},{\"name\":\"heat\",\"kind\":\"field-quantity\",\"unit\":\"W\",\"values\":[8.050524]}";
        assert_eq!(lines(&answer(steady, "")), ["heat: 8.051 W"]);
        assert_eq!(
            lines(&answer(MICROPHONE, "")),
            ["mb (microphone): -18.9 Pa at the end, between -18.9 Pa and 83.4 Pa over the run"]
        );
        let modes = "{\"name\":\"modal.natural_rad_s\",\"kind\":\"modal-spectrum\",\"unit\":\"rad/s\",\"values\":[62.83]},{\"name\":\"modal.frequency_hz\",\"kind\":\"modal-spectrum\",\"unit\":\"Hz\",\"values\":[10.0,25.5]}";
        assert_eq!(
            lines(&answer(modes, "")),
            ["natural frequencies: 10 Hz, 25.5 Hz"]
        );
    }

    #[test]
    fn only_a_stored_pass_is_called_a_yes() {
        let last = |requirement: &str| lines(&answer(MICROPHONE, requirement))[1].clone();
        assert_eq!(
            last(&requirement(16.5, "pass", "null", "")),
            "quiet: highest mb 83.5 Pa, at most 100 Pa: yes, 16.5 Pa are left"
        );
        let measured = requirement(16.5, "pass", "null", "").replace(
            r#""unmeasured_terms":[]"#,
            r#""unmeasured_terms":[],"terms":[{"kind":"measurement","value":1.5}]"#,
        );
        assert!(last(&measured).contains("yes, 15 Pa remain after allowing for the known errors"));
        assert!(
            last(&requirement(-2.5, "fail", "null", "")).ends_with("no, it is 2.5 Pa too much")
        );
        assert!(
            last(&requirement(16.5, "indeterminate", "16.25", "\"roundoff\",\"model-form\""))
                .ends_with("not decided, nobody measured the error of rounding, the physical model; the answer is yes unless those errors are together more than 16.25 Pa")
        );
        assert!(
            last(&requirement(0.5, "indeterminate", "null", ""))
                .ends_with("not decided, the known errors reach across the limit")
        );
        // 126.5 Pa of 100 Pa is a no until the errors are shown to be large enough to undo it.
        assert!(
            last(&requirement(-26.5, "indeterminate", "26.25", "\"model-form\""))
                .ends_with("126.5 Pa, at most 100 Pa: not decided, nobody measured the error of the physical model; the answer is no unless that error is more than 26.25 Pa")
        );
    }

    /// The rows of the shipped `examples/heatsink-fan`, with its verdict and with two others.
    #[test]
    fn a_cooling_run_gives_its_temperature_beside_the_verdict() {
        let report = |margin: f64, outcome: &str, headroom: &str, unmeasured: &str| {
            let text = format!(
                r#"{{"qois":[{{"name":"temperature-max","value":296.995512,"unit":"kelvin"}},{{"name":"fan-power","value":0.6125,"unit":"watt"}}],"requirements":[{{"qoi":"temperature-max","region":"metal","effective_limit":348.15,"required_margin":5.0,"nominal_margin":{margin:?},"outcome":{outcome:?},"unmeasured_terms":[{unmeasured}],"decision_headroom":{headroom}}}]}}"#
            );
            let answer = Answer::of_cooling(&text).expect("a report");
            let json = format!("{{\"a\":1{}}}", answer.json());
            let json = JsonValue::parse(&json).expect("the rows are JSON");
            let stored = json.get("requirements").and_then(JsonValue::as_array);
            assert_eq!(stored.unwrap()[0].f64_field("required_margin"), Some(5.0));
            lines(&answer)
        };
        assert_eq!(
            report(
                51.154488,
                "indeterminate",
                "24.775523",
                "\"discretization\""
            ),
            [
                "fan-power: 0.6125 W",
                "metal: temperature-max 297.00 K, at most 348.15 K with 5 K to spare: not decided, nobody measured the error of the mesh and the time steps; the answer is yes unless that error is more than 24.78 K. The hottest point is 23.85 °C and the limit is 75.00 °C",
            ]
        );
        // 18.53 K beyond the limit with 9.06 K of measured errors; the stored rest of the margin is negative.
        let hot = report(-18.53, "indeterminate", "-32.59", "\"boundary-conditions\"");
        assert!(
            hot[1].contains("the answer is no unless that error is more than 14.47 K"),
            "{}",
            hot[1]
        );
        let last = |margin: f64, outcome: &str| report(margin, outcome, "null", "")[1].clone();
        assert!(last(51.154488, "satisfied").contains(": yes, 46.15 K are left"));
        assert!(last(4.5, "violated").contains("shortfall including the required margin is 0.5 K"));
        assert!(
            last(-24.54, "violated").contains("shortfall including the required margin is 29.54 K")
        );
    }

    #[test]
    fn a_cooling_run_says_what_each_joint_costs() {
        let report = r#"{"qois":[{"name":"temperature-max","value":303.15,"unit":"kelvin"}],"requirements":[],
            "joints":[{"name":"glue","mean_step_k":0.5,"heat_a_to_b_w":5.0,"area_m2":1.0,"at_the_end":false},
                      {"name":"pad","mean_step_k":-10.00000000002788,"heat_a_to_b_w":-0.12000000000033463,"area_m2":0.0012,"at_the_end":true}]}"#;
        let text = explained_cooling(report);
        let lines: Vec<&str> = text.lines().skip(2).collect();
        assert_eq!(
            lines,
            [
                "  joint pad: 10 K between its two faces, with 0.12 W through it, at the end of the run",
                "  joint glue: 0.5 K between its two faces, with 5 W through it",
            ],
            "{text}"
        );
        let without = r#"{"qois":[{"name":"temperature-max","value":303.15,"unit":"kelvin"}],"requirements":[]}"#;
        assert!(!explained_cooling(without).contains("joint"));
    }

    #[test]
    fn cooling_answer_deducts_the_error_budget_once() {
        let report = r#"{
            "qois":[{"name":"temperature-max","value":302.69,"unit":"kelvin",
                     "total_budget":23.82,"known_half_width":23.82}],
            "requirements":[{"qoi":"temperature-max","region":"metal","effective_limit":353.15,
                "required_margin":5,"nominal_margin":50.46,"outcome":"satisfied","unmeasured_terms":[]}],
            "budget_terms":[{"qoi":"temperature-max","kind":"boundary-conditions","value":20.02},
                            {"qoi":"temperature-max","kind":"model-form","value":3.8}]
        }"#;
        let lines = cooling_verdicts(report).unwrap();
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        assert!(line.contains("21.64 K remain"), "{line}");
        assert!(
            line.contains("29.54 °C") && line.contains("80.00 °C"),
            "{line}"
        );
        assert!(
            line.contains("20.02 K from the given temperatures, flows and loads (84%)"),
            "{line}"
        );
        assert!(explained_cooling(report).contains(line));
        let inputs = "an ambient range of 20 to 40 °C and a fan pressure tolerance of ±5%";
        let detailed = report.replace(
            r#""budget_terms":"#,
            &format!(r#""budget_attribution":[{{"group":"source:boundary-conditions","state":"known","reason":"{inputs}"}}],"budget_terms":"#),
        );
        let line = &cooling_verdicts(&detailed).unwrap()[0];
        assert!(
            line.contains(&format!("20.02 K from {inputs} (84%)")),
            "{line}"
        );
        assert!(explained_cooling(&detailed).contains(line));
    }

    #[test]
    fn a_kitchen_says_what_it_found_and_what_it_left_out() {
        let report = |bill: &str, flags: &str| {
            let circuits = r#"{"circuit_id":"lamp","connected_w":100,"continuous_limit_w":1536,"utilization":0.065},{"circuit_id":"oven","connected_w":18000,"continuous_limit_w":23057.06,"utilization":0.781}"#;
            let gas = r#"{"header_id":"main","connected_firing_w":60000,"capacity_w":80000}"#;
            let missing = r#""staff_motion: needs station visit schedules","hood_capture[h-1]: needs operation.heat_release for: oven""#;
            JsonValue::parse(&format!(
                "{{{bill}\"circuits\":[{circuits}],\"demand\":{{\"connected_electric_kw\":18.1}},\"flags\":[{flags}],\
                 \"gas_headers\":[{gas}],\"hoods\":[],\"not_computed\":[{missing}]}}"
            ))
            .unwrap()
        };
        assert_eq!(
            kitchen_result(&report("", ""), "k/kitchen_run.json"),
            "result
  all electric appliances together are rated at 18.1 kW
  the fullest circuit is `oven`: 18 kW of the 23.06 kW it may carry for hours
  gas line `main`: burners of 60 kW on a line for 80 kW
  the checks that ran found nothing wrong: the plan, the circuits, the gas lines
  not computed: staff motion, hood capture of h-1; `not_computed` in the report says what each one needs
  every value: k/kitchen_run.json
"
        );
        let bill = r#""bill":{"currency":"USD","month":{"total_cost":1563.281},"lines":[{"line":"Electricity","quantity":4226.1,"unit":"kWh","rate":0.14,"amount":591.654},{"line":"Fixed","quantity":1,"unit":"month","rate":0,"amount":0}]},"#;
        let flags = r#"{"code":"IMC_CANOPY_OVERHANG_SHORT","subject":"hood-1|fryer|y_max"},{"code":"NEW_CODE","subject":"a|b"}"#;
        let words = kitchen_result(&report(bill, flags), "r.json");
        for line in [
            "  the month's bill is 1563 $\n",
            "  Electricity: 4226 kWh at 0.14 $ make 592 $\n",
            "  found: the hood does not reach 152 mm past `fryer` (IMC 507.4.1)\n",
            "  found: NEW_CODE, a|b\n",
        ] {
            assert!(words.contains(line), "no {line:?} in {words}");
        }
        assert!(!words.contains("nothing wrong"), "{words}");
        assert!(!words.contains("Fixed"), "{words}");
    }

    /// The numbers are those of the shipped warm side with its booster at 6 kW, of its lamp, and of the fries.
    #[test]
    fn a_kitchen_says_how_the_food_and_the_water_come_out() {
        let kitchen = |days: &str, flags: &str| {
            JsonValue::parse(&format!(
                r#"{{"bill":{{"day_types":[{days}]}},"flags":[{flags}],"recipe":{{"batches":[
                {{"batch_id":"potatoes","served":{{"took_s":720,"mean_k":315.657,"core_k":319.682,"weight_kg":0.435032,"yield_fraction":0.639754}}}}]}}}}"#
            ))
            .unwrap()
        };
        let day = |name: &str, below: u32, coldest: f64| {
            format!(
                r#"{{"day_type":"{name}","appliances":[
                {{"fixture_id":"griddle"}},
                {{"fixture_id":"booster","draws":{{"count":160,"below_180f":{below},"coldest_out_k":{coldest}}}}},
                {{"fixture_id":"kettle","batches":[{{"heat_up_s":2685,"out_k":363.055}},{{"heat_up_s":null,"out_k":340.15}},{{"heat_up_s":null,"out_k":null}}]}},
                {{"fixture_id":"lamp","held":[{{"food":"chicken","centre_k":337.934,"water_lost":0.023}}]}},
                {{"fixture_id":"oven","reheated":[
                  {{"food":"rice","mean_k":337.251,"coldest_k":305.626,"coldest_at_165f_after_s":null,"water_lost":0.026,"known_gap":"the food dries too far here: 46 g and 58"}},
                  {{"food":"rice","mean_k":359.723,"coldest_k":350.0,"coldest_at_165f_after_s":200,"water_lost":0.132}},
                  {{"food":"sauce","mean_k":357.17,"coldest_k":null,"coldest_at_165f_after_s":null}}]}}]}}"#
            )
        };
        let found = r#"{"code":"HOT_RINSE_BELOW_180F","subject":"booster"}"#;
        let words = kitchen_result(&kitchen(&day("open", 159, 341.768), found), "k.json");
        assert_eq!(
            words,
            "result
  batch `potatoes` is served after 12 min: 42.5 °C (108.5 °F) on average, 46.5 °C (115.8 °F) in the middle, 0.435 kg, 64 % of what went in; no measured recipe to compare with
  `booster`: 160 rinses, 159 below 180 °F, the coldest 68.6 °C (155.5 °F)
  `kettle`: 2 of 3 batches, taken out at 67.0 °C (152.6 °F) or more, hot after 45 min at the latest; 1 taken out before it was hot
  `lamp`: 1 plate of chicken, 64.8 °C (148.6 °F) or more in the middle; up to 2 % of its water lost
  `oven`: 2 loads of rice, 64.1 °C (147.4 °F) or more on average, the coldest spot 32.5 °C (90.5 °F); in 1 a spot never reached 165 °F; up to 13 % of its water lost; in this model: the food dries too far
  `oven`: 1 load of sauce, 84.0 °C (183.2 °F) or more on average
  found: rinse water leaves `booster` below 180 °F, too cold for most hot-water dishwashers (FDA Food Code 4-501.112)
  every value: k.json
"
        );
        // Hot enough on every day: said for each kind of day, and named among the checks.
        let days = [day("open", 0, 356.241), day("sunday", 0, 356.35)].join(",");
        let words = kitchen_result(&kitchen(&days, ""), "k.json");
        for line in [
            "  on `open` days `booster`: 160 rinses, none below 180 °F, the coldest 83.1 °C (181.6 °F)\n",
            "  on `sunday` days `booster`: 160 rinses, none below 180 °F, the coldest 83.2 °C (181.8 °F)\n",
            "  the checks that ran found nothing wrong: the plan, the rinse water\n",
        ] {
            assert!(words.contains(line), "no {line:?} in {words}");
        }
    }

    /// A search that ran out of time cannot be resumed, one that was told to pause can.
    #[test]
    fn a_shape_search_says_what_it_found_and_how_to_go_on() {
        let lines = |status: &str, capped: bool| {
            let report = format!(
                "{{\"status\":\"{status}\",\"iterations_completed\":29,\"target_iterations\":32,\
                 \"final_compliance_j\":2.41475790334903593e1,\"final_material_area_m2\":4.50319871331104793e-1,\
                 \"volume_target_m2\":4.5e-1}}"
            );
            shape_lines(
                &JsonValue::parse(&report).unwrap(),
                capped,
                "study-1",
                "s.db",
            )
        };
        assert_eq!(
            lines("budget-exhausted", false),
            [
                "the last shape: compliance 24.15 J, the work of its load; a stiffer shape has less",
                "material: 0.4503 m^2, the file asks for 0.45 m^2",
                "not finished: the time that the file allows was used up after 29 of 32 steps; raise its `:wall-time` and start the study again",
            ]
        );
        let paused = lines("budget-exhausted", true);
        assert!(
            paused[2].ends_with("frankensim study --resume study-1 s.db"),
            "{paused:?}"
        );
        assert!(lines("completed", false)[2].contains("a better shape may exist"));
        // The numbers of examples/marquee/bracket-2d.fsim.
        let judged = JsonValue::parse(
            r#"{"status":"completed","iterations_completed":32,"target_iterations":32,"final_compliance_j":11.954025,
                "compliance_limit":{"lower_limit_j":10.487244},
                "design_compliance":{"estimate_j":13.210132,"above_limit_percent":{"from":20.80765,"to":31.11996},
                "error_terms":{"discretization_cut_cells_and_quadrature_j":0.5407385}}}"#,
        )
        .unwrap();
        assert_eq!(
            shape_lines(&judged, false, "r", "l")[..2],
            [
                "the last shape: compliance about 13.21 J, give or take 0.55 J, by the trend of finer grids (11.95 J on the study's own grid); it is the work of the load, a stiffer shape has less",
                "no shape with this much material can get below 10.487 J under this load, proved for the flat problem; this one is 20 to 32 % above that",
            ]
        );
        assert!(lines("constraint-unmet", false)[2].contains("`:max-iterations`"));
        let none =
            JsonValue::parse("{\"status\":\"budget-exhausted\",\"final_compliance_j\":null}")
                .unwrap();
        assert_eq!(
            shape_lines(&none, false, "r", "l")[0],
            "no shape was solved"
        );
    }

    /// `explain` on a cooling run and on an assembly run: the largest known error first, and one that nobody measured
    /// is not counted as zero.
    #[test]
    fn explain_says_what_each_error_is_worth() {
        let report = r#"{"qois":[{"name":"temperature-max","value":309.044107,"unit":"kelvin"}],"requirements":[{"qoi":"temperature-max","region":"body","effective_limit":348.15,"required_margin":0.0,"nominal_margin":39.105893,"outcome":"indeterminate","unmeasured_terms":["discretization"],"decision_headroom":36.44}],"budget_terms":[{"qoi":"temperature-max","kind":"geometry","state":"interval","value":0.017973},{"qoi":"temperature-max","kind":"model-form","state":"interval","value":2.647782},{"qoi":"fan-power","kind":"model-form","state":"interval","value":9.0},{"qoi":"temperature-max","kind":"discretization","state":"no-data","value":null}]}"#;
        assert_eq!(
            explained_cooling(report),
            "result
  body: temperature-max 309.04 K, at most 348.15 K: not decided, nobody measured the error of the mesh and the time steps; the answer is yes unless that error is more than 36.44 K. The hottest point is 35.89 °C and the limit is 75.00 °C
    the known errors, each at its largest, add up to 2.666 K:
      2.648 K from the physical model
      0.01797 K from the sizes of the parts
    nobody measured: the mesh and the time steps
"
        );
        let term = |kind: &str, value: f64| format!("{{\"kind\":{kind:?},\"value\":{value:?}}}");
        let terms = [term("roundoff", 1.5e-14), term("parameters", 0.25)].join(",");
        let row = |id: &str| {
            requirement(16.5, "pass", "null", "")
                .replace("quiet", id)
                .replace(
                    "\"unmeasured_terms\"",
                    &format!("\"terms\":[{terms}],\"unmeasured_terms\""),
                )
        };
        let budget = format!("{{\"requirements\":[{},{}]}}", row("quiet"), row("law"));
        let probes = format!("{{\"probes\":[{MICROPHONE}]}}");
        assert_eq!(
            explained_assembly(Some(&probes), Some(&budget), &[]),
            "result
  mb (microphone): -18.9 Pa at the end, between -18.9 Pa and 83.4 Pa over the run
  quiet: highest mb 83.5 Pa, at most 100 Pa: yes, 16.25 Pa remain after allowing for the known errors. Known errors total 0.25 Pa. The largest is 0.25 Pa from the material's numbers (100%)
    the known errors, each at its largest, add up to 0.25 Pa:
      0.25 Pa from the material's numbers
      1.500e-14 Pa from rounding
  law: highest mb 83.5 Pa, at most 100 Pa: yes, 16.25 Pa remain after allowing for the known errors. Known errors total 0.25 Pa. The largest is 0.25 Pa from the material's numbers (100%)
"
        );
        assert_eq!(explained_assembly(None, Some(&budget), &[]), "");
    }

    #[test]
    fn a_value_still_nearing_its_limit_at_the_end_of_the_run_says_so() {
        let row = |kind: &str, values: &str| {
            format!("{{\"name\":\"mb\",\"kind\":{kind:?},\"unit\":\"Pa\",\"values\":[{values}]}}")
        };
        let said = |kind: &str, values: &str, margin: f64, turn: &dyn Fn(String) -> String| {
            let limit = turn(requirement(margin, "pass", "null", ""));
            answer(&row(kind, values), &limit).verdicts().remove(0)
        };
        let same = |r: String| r;
        let rising = said("microphone", "0.0,40.0,83.5", 16.5, &same);
        assert!(
            rising.ends_with("yes, 16.5 Pa are left. It was still rising when the run ended, by 43.5 Pa in the last tenth, so a longer run can break the limit"),
            "{rising}"
        );
        // Settled, past its peak, broken already, or a list of modes and not a course of time.
        for (kind, values, margin) in [
            ("microphone", "0.0,83.45,83.5", 16.5),
            ("microphone", "0.0,83.5,60.0", 16.5),
            ("microphone", "0.0,40.0,126.5", -26.5),
            ("modal-spectrum", "10.0,40.0,83.5", 16.5),
            ("field-quantity", "83.5", 16.5),
        ] {
            let quiet = said(kind, values, margin, &same);
            assert!(!quiet.contains("when the run ended"), "{quiet}");
        }
        let least = |r: String| {
            r.replace("\"max\"", "\"min\"")
                .replace("at-most", "at-least")
        };
        let falling = said("thermocouple", "150.0,120.0,101.0", 1.0, &least);
        assert!(
            falling.contains("still falling when the run ended, by 19 Pa"),
            "{falling}"
        );
        assert!(!said("thermocouple", "0.0,40.0,83.5", 16.5, &least).contains("run ended"));
    }

    #[test]
    fn a_limit_of_another_analysis_is_named_and_not_passed_over() {
        let probes = format!("{{\"probes\":[{MICROPHONE}]}}");
        let budget = format!(
            "{{\"requirements\":[{}]}}",
            requirement(16.5, "pass", "null", "")
        );
        // `quiet` names no analysis and was answered here, because this run has its probe.
        let others = [("quiet".into(), "transient"), ("pitch".into(), "modal")];
        let answer = Answer::of_assembly(&probes, Some(&budget), &others).unwrap();
        let said: Vec<String> = answer.not_looked_at().collect();
        assert_eq!(
            said,
            ["pitch: not looked at in this run; `--analysis modal` answers it"]
        );
        let json = JsonValue::parse(&format!("{{\"a\":1{}}}", answer.json())).unwrap();
        let left = json
            .get("requirements_not_run")
            .and_then(JsonValue::as_array);
        assert_eq!(left.map(<[JsonValue]>::len), Some(1), "{json:?}");
        let words = explained_assembly(Some(&probes), Some(&budget), &others);
        assert!(words.ends_with(&format!("  {}\n", said[0])), "{words}");

        // A run that answers none of the limits does not say that the file asks for nothing.
        let none = Answer::of_assembly("{\"probes\":[]}", None, &others).unwrap();
        assert!(none.values(MOST).is_empty());
        assert_eq!(none.not_looked_at().count(), 2);
    }
}
