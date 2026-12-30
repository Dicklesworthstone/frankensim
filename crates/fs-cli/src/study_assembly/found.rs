//! What a study over an assembly found, for the person who started it: the best design, or how a
//! value spreads when the inputs do.
//!
//! The lines come from the report that the run stored. Nothing is solved or decided again, so a study
//! that is started twice says the same. The JSON output holds these numbers in its receipt already.

use std::fmt::Write as _;
use std::path::Path;

use fs_ledger::Ledger;

use super::linked;
use crate::cli_output::{amount, escape_text, figure};
use crate::json_read::JsonValue;
use crate::run_answer::{measured, requirement_lines};
use crate::{CommandOutput, OutputMode};

/// Add the result to the text of a study, as its last lines.
pub(super) fn add(
    out: &mut CommandOutput,
    ledger: &Ledger,
    ledger_path: &Path,
    run: &str,
    receipt: &str,
    mode: OutputMode,
) {
    if matches!(mode, OutputMode::Json) {
        return;
    }
    let report = JsonValue::parse(receipt)
        .ok()
        .and_then(|receipt| linked(ledger, &receipt, "report_json", "study-report-json").ok())
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .and_then(|text| JsonValue::parse(&text).ok());
    let Some(report) = report else {
        return;
    };
    let ledger = escape_text(&ledger_path.to_string_lossy());
    out.stdout.push_str("result\n");
    for line in lines(&report, run, &ledger) {
        let _ = writeln!(out.stdout, "  {line}");
    }
    let _ = writeln!(
        out.stdout,
        "  the figures behind it: frankensim report {run} {ledger}"
    );
}

pub(in crate::study) fn lines(report: &JsonValue, run: &str, ledger: &str) -> Vec<String> {
    let mut lines = if report.str_field("kind") == Some("uncertainty") {
        spread(report)
    } else {
        design(report)
    };
    if report.str_field("status") != Some("completed") {
        let solves = figure(report.f64_field("evaluations_used").unwrap_or(0.0));
        // A resumed study keeps the budget of its file, so only a pause can be resumed.
        lines.push(match report.str_field("stop_reason").unwrap_or_default() {
            "max-evals" => format!(
                "not finished: the {solves} solves that the file allows are used up; raise its `max-evals` and start the study again"
            ),
            "wall-time budget exhausted" => format!(
                "not finished: the time that the file allows is used up after {solves} solves; raise its `wall-time` and start the study again"
            ),
            _ => format!(
                "not finished: stopped after {solves} solves; to go on: frankensim study --resume {run} {ledger}"
            ),
        });
    }
    lines
}

fn design(report: &JsonValue) -> Vec<String> {
    let best = report.get("best_design");
    let Some(value) = best.and_then(|b| b.f64_field("raw_objective_qoi")) else {
        return vec!["no design was solved".to_owned()];
    };
    let word = |key: &str| report.str_field(key).unwrap_or_default();
    let unit = best
        .and_then(|b| b.str_field("objective_unit"))
        .unwrap_or_default();
    let goal = match (
        word("objective_sense"),
        report.f64_field("objective_target"),
    ) {
        ("target", Some(target)) => format!("the goal is {}", amount(target, unit)),
        ("maximize", _) => "the highest found".to_owned(),
        _ => "the lowest found".to_owned(),
    };
    let mut lines = vec![format!(
        "best design: {} {}, {goal} in {} solves",
        escape_text(&measured(word("objective_stat"), word("objective_probe"))),
        amount(value, unit),
        figure(report.f64_field("evaluations_used").unwrap_or(0.0))
    )];
    let cases: Vec<String> = best
        .map(|b| rows(b, "scenario_results"))
        .unwrap_or_default()
        .iter()
        .filter_map(|case| {
            let value = amount(case.f64_field("raw_objective_qoi")?, unit);
            Some(format!(
                "{value} in `{}`",
                escape_text(case.str_field("name")?)
            ))
        })
        .collect();
    if !cases.is_empty() {
        lines.push(format!(
            "the worst of the {} cases counts: {}",
            cases.len(),
            cases.join(", ")
        ));
    }
    lines.extend(rows(report, "variables").iter().filter_map(variable));
    for card in rows(report, "card_variables") {
        if let (Some(name), Some(part), Some(hash)) = (
            card.str_field("name"),
            card.str_field("part"),
            card.str_field("card_hash"),
        ) {
            lines.push(format!(
                "{} of {}: material card {}",
                escape_text(name),
                escape_text(part),
                hash.get(..12).unwrap_or(hash)
            ));
        }
    }
    let constraints = rows(report, "constraints");
    // The error budget names a constraint of the study by its place, the study by its name.
    let assessed = report
        .get("optimum_qoi_budget")
        .map(|budget| {
            requirement_lines(budget, |id| {
                let name = constraints
                    .iter()
                    .find(|c| c.str_field("budget_id") == Some(id))
                    .and_then(|c| c.str_field("name"))
                    .unwrap_or(id);
                let case = rows(budget, "requirements")
                    .iter()
                    .find(|row| row.str_field("id") == Some(id))
                    .and_then(|row| row.str_field("scenario"));
                case.map_or_else(
                    || name.to_owned(),
                    |case| format!("{name} in the case `{case}`"),
                )
            })
        })
        .unwrap_or_default();
    lines.extend(assessed);
    lines.extend(constraints.iter().filter_map(unassessed));
    match word("stop_reason") {
        "dfo-evaluation-limit" | "max-evals" | "max-iters" => lines.push(
            "the search ended at the number of solves that the file allows, so a better design may exist"
                .to_owned(),
        ),
        "terminal-kkt-nonincumbent" => lines.push(
            "the search settled at another design than this one, so do not take this for an optimum"
                .to_owned(),
        ),
        _ => {}
    }
    lines
}

fn variable(row: &JsonValue) -> Option<String> {
    let selected = row.f64_field("selected")?;
    let (lower, upper) = (row.f64_field("lower")?, row.f64_field("upper")?);
    let unit = si_unit(row.str_field("si_dimensions").unwrap_or_default());
    let edge = 1e-6 * (upper - lower);
    let place = if selected - lower <= edge {
        "the lowest value allowed".to_owned()
    } else if upper - selected <= edge {
        "the highest value allowed".to_owned()
    } else {
        format!("allowed from {} to {}", figure(lower), figure(upper))
    };
    Some(format!(
        "{}: {}, {place}",
        escape_text(row.str_field("name")?),
        amount(selected, &unit)
    ))
}

/// A constraint that the error budget does not cover: what this one solve gave.
fn unassessed(row: &JsonValue) -> Option<String> {
    if row.str_field("budget_id").is_some() {
        return None;
    }
    let unit = row.str_field("unit")?;
    let held = match row.get("nominal_compliant")? {
        JsonValue::Bool(true) => "kept",
        JsonValue::Bool(false) => "broken",
        _ => return None,
    };
    Some(format!(
        "{}: {} {}, {} {}: {held} in this solve, whose error nobody assessed",
        escape_text(row.str_field("name")?),
        escape_text(&measured(row.str_field("stat")?, row.str_field("probe")?)),
        amount(row.f64_field("value")?, unit),
        row.str_field("relation")?.replace('-', " "),
        amount(row.f64_field("limit")?, unit)
    ))
}

fn spread(report: &JsonValue) -> Vec<String> {
    let word = |key: &str| report.str_field(key).unwrap_or_default();
    let unit = word("unit");
    let what = escape_text(&measured(word("stat"), word("probe")));
    let first_order = word("method") == "tangent";
    let mut lines = Vec::new();
    if let Some(mean) = report.f64_field("mean") {
        let mut line = format!("{what}: {}", amount(mean, unit));
        if first_order {
            line.push_str(" at the middle of the inputs");
        } else {
            let _ = write!(
                line,
                " on average over {} solves",
                figure(report.f64_field("samples_completed").unwrap_or(0.0))
            );
            if let Some(error) = report.f64_field("standard_error") {
                let _ = write!(line, ", standard error {} {unit}", figure(error));
            }
        }
        lines.push(line);
    }
    if let (Some(low), Some(high)) = (report.f64_field("q05"), report.f64_field("q95")) {
        lines.push(format!(
            "nine of ten cases lie between {} and {}{}",
            amount(low, unit),
            amount(high, unit),
            if first_order {
                ", if the inputs act linearly"
            } else {
                ""
            }
        ));
    }
    if let (Some(limit), Some(share)) = (
        report.f64_field("requirement_limit"),
        report.f64_field("compliance_prob"),
    ) {
        let mut line = format!(
            "{}: {} {}: kept in {} % of the cases",
            escape_text(report.str_field("requirement_id").unwrap_or("requirement")),
            word("requirement_relation").replace('-', " "),
            amount(
                limit,
                report.str_field("requirement_unit").unwrap_or_default()
            ),
            figure(100.0 * share)
        );
        let bounds = report
            .get("anytime_cs")
            .and_then(|cs| Some((cs.f64_field("lo")?, cs.f64_field("hi")?)));
        if let (Some((low, high)), Some(alpha)) = (bounds, report.f64_field("alpha")) {
            // Rounded outward: the printed range must not be narrower than the proven one.
            let _ = write!(
                line,
                "; the true share is between {} and {} % with {} % confidence",
                (1000.0 * low).floor() / 10.0,
                (1000.0 * high).ceil() / 10.0,
                figure(100.0 * (1.0 - alpha))
            );
        } else if first_order {
            line.push_str(", if the inputs act linearly");
        } else {
            line.push_str(" that were drawn");
        }
        lines.push(line);
    }
    if lines.is_empty() {
        lines.push("no case was solved".to_owned());
    }
    lines
}

fn rows<'a>(report: &'a JsonValue, key: &str) -> &'a [JsonValue] {
    report
        .get(key)
        .and_then(JsonValue::as_array)
        .unwrap_or_default()
}

/// `[L=1, M=1, T=-2, Theta=0, I=0, N=0]` as `N`; what has no short name stays a product, such as `m*s^-2`.
fn si_unit(dimensions: &str) -> String {
    let unit = |symbol: &str| match symbol {
        "L" => "m",
        "M" => "kg",
        "T" => "s",
        "Theta" => "K",
        "I" => "A",
        _ => "mol",
    };
    let product = dimensions
        .trim_matches(['[', ']'])
        .split(", ")
        .filter_map(|part| part.split_once('='))
        .filter(|(_, power)| *power != "0")
        .map(|(symbol, power)| match power {
            "1" => unit(symbol).to_owned(),
            power => format!("{}^{power}", unit(symbol)),
        })
        .collect::<Vec<_>>()
        .join("*");
    match product.as_str() {
        "m*kg*s^-2" => "N".to_owned(),
        // An energy or a torque: the dimensions do not tell which.
        "m^2*kg*s^-2" => "N*m".to_owned(),
        "m^-1*kg*s^-2" => "Pa".to_owned(),
        "m^2*kg*s^-3" => "W".to_owned(),
        "kg*s^-2" => "N/m".to_owned(),
        "m*s^-1" => "m/s".to_owned(),
        _ => product,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(report: &str) -> Vec<String> {
        lines(
            &JsonValue::parse(report).expect("a report"),
            "study-1",
            "x.db",
        )
    }

    /// The stored rows of `examples/studies/hairspring_rate_study.fsim`.
    #[test]
    fn a_design_study_names_its_best_design_and_how_near_it_is_to_the_goal() {
        let report = |status: &str, stop: &str, selected: f64| {
            format!(
                r#"{{"kind":"design","status":"{status}","stop_reason":"{stop}","objective_probe":"turn","objective_stat":"beat-frequency","objective_sense":"target","objective_target":4.0,"evaluations_used":16,"variables":[{{"name":"blade_thickness","si_dimensions":"[L=1, M=0, T=0, Theta=0, I=0, N=0]","lower":4e-05,"upper":6.5e-05,"selected":{selected:?}}}],"card_variables":[],"constraints":[],"best_design":{{"raw_objective_qoi":4.001719649387857,"objective_unit":"Hz"}},"optimum_qoi_budget":{{"requirements":[{{"id":"swing_cap","probe":"turn","stat":"max","unit":"rad","relation":"at-most","limit":4.5,"nominal":3.181540483091721,"nominal_margin":1.3184595169082791,"outcome":"indeterminate","decision_headroom":1.3028988308607243,"unmeasured_terms":["geometry","measurement"]}}]}}}}"#
            )
        };
        assert_eq!(
            said(&report("completed", "dfo-simplex-small", 5.59765625e-05)),
            [
                "best design: beat frequency of turn 4.002 Hz, the goal is 4 Hz in 16 solves",
                "blade_thickness: 5.598e-5 m, allowed from 4.000e-5 to 6.500e-5",
                "swing_cap: highest turn 3.182 rad, at most 4.5 rad: not decided, nobody measured the error of the sizes of the parts, the measurement; the answer is yes unless those errors are together more than 1.303 rad",
            ]
        );
        let paused = said(&report(
            "budget-exhausted",
            "evaluation-limit-this-invocation",
            6.5e-05,
        ));
        assert_eq!(
            paused[1],
            "blade_thickness: 6.500e-5 m, the highest value allowed"
        );
        assert_eq!(
            paused[3],
            "not finished: stopped after 16 solves; to go on: frankensim study --resume study-1 x.db"
        );
        let spent = said(&report("budget-exhausted", "max-evals", 6.5e-05));
        assert!(!spent.concat().contains("--resume"), "{spent:?}");
        assert!(spent[3].starts_with("the search ended at the number of solves"));
    }

    /// A constraint of the study appears once: by its own name when its error was assessed, and with
    /// what the one solve gave when it was not.
    #[test]
    fn a_constraint_appears_once_and_an_unassessed_one_is_no_verdict() {
        let report = |id: &str, budget: &str| {
            format!(
                r#"{{"kind":"design","status":"completed","stop_reason":"kkt-converged","objective_probe":"mass_pos","objective_stat":"final","objective_sense":"minimize","objective_target":null,"evaluations_used":29,"variables":[],"card_variables":[],"constraints":[{{"name":"final_vel_cap","probe":"mass_vel","stat":"final","unit":"m/s","limit":0.32,"relation":"at-most","value":0.3114677938112673,"nominal_margin":0.008532206188732683,"nominal_compliant":true,"budget_id":{id}}}],"best_design":{{"raw_objective_qoi":0.008094470439174368,"objective_unit":"m"}},"optimum_qoi_budget":{budget}}}"#
            )
        };
        let assessed = said(&report(
            "\"study.0.final_vel_cap\"",
            r#"{"requirements":[{"id":"study.0.final_vel_cap","probe":"mass_vel","stat":"final","unit":"m/s","relation":"at-most","limit":0.32,"nominal":0.3114677938112673,"nominal_margin":0.008532206188732683,"outcome":"pass","decision_headroom":0.007,"unmeasured_terms":[]}]}"#,
        ));
        assert_eq!(
            assessed,
            [
                "best design: mass_pos 0.008094 m, the lowest found in 29 solves",
                "final_vel_cap: mass_vel 0.3115 m/s, at most 0.32 m/s: yes, 0.008532 m/s are left",
            ]
        );
        assert_eq!(
            said(&report("null", "null"))[1],
            "final_vel_cap: mass_vel 0.3115 m/s, at most 0.32 m/s: kept in this solve, whose error nobody assessed"
        );
    }

    /// Two operating cases: the goal comes from one, the limit is answered by the other.
    #[test]
    fn a_limit_names_the_operating_case_that_answers_it() {
        assert_eq!(
            said(
                r#"{"kind":"design","status":"completed","stop_reason":"doe-complete","objective_probe":"heat","objective_stat":"final","objective_sense":"target","objective_target":3.4,"evaluations_used":4,"variables":[],"card_variables":[],"constraints":[{"name":"cap","probe":"heat","stat":"final","unit":"W","limit":3.35,"relation":"at-most","value":3.316,"nominal_margin":0.034,"nominal_compliant":true,"budget_id":"study.0.cap"}],"best_design":{"raw_objective_qoi":3.122,"objective_unit":"W","scenario_results":[{"name":"warm","raw_objective_qoi":3.122},{"name":"hotter","raw_objective_qoi":3.316}]},"optimum_qoi_budget":{"requirements":[{"scenario":"hotter","id":"study.0.cap","probe":"heat","stat":"final","unit":"W","relation":"at-most","limit":3.35,"nominal":3.316,"nominal_margin":0.034,"outcome":"pass","decision_headroom":null,"unmeasured_terms":[]}]}}"#
            ),
            [
                "best design: heat 3.122 W, the goal is 3.4 W in 4 solves",
                "the worst of the 2 cases counts: 3.122 W in `warm`, 3.316 W in `hotter`",
                "cap in the case `hotter`: heat 3.316 W, at most 3.35 W: yes, 0.034 W are left",
            ]
        );
    }

    /// The stored rows of `srm1453_slab_uq.fsim` and `gas_piston_temperature_uq.fsim`.
    #[test]
    fn an_uncertainty_study_gives_its_spread_and_the_share_that_keeps_the_limit() {
        assert_eq!(
            said(
                r#"{"kind":"uncertainty","status":"completed","stop_reason":"anytime-converged","method":"anytime-pass-prob","probe":"slab_heat_rate","stat":"final","unit":"W","requirement_id":"slab_heat_limit","requirement_unit":"W","requirement_relation":"at-most","requirement_limit":3.35,"alpha":0.05,"samples_completed":108,"mean":3.1259913597287805,"standard_error":0.0038201407812569056,"q05":3.0676052018463733,"q95":3.197205499022607,"compliance_prob":1.0,"anytime_cs":{"mean":1.0,"lo":0.8503941123976896,"hi":1.0}}"#
            ),
            [
                "slab_heat_rate: 3.126 W on average over 108 solves, standard error 0.00382 W",
                "nine of ten cases lie between 3.068 W and 3.197 W",
                "slab_heat_limit: at most 3.35 W: kept in 100 % of the cases; the true share is between 85 and 100 % with 95 % confidence",
            ]
        );
        assert_eq!(
            said(
                r#"{"kind":"uncertainty","status":"completed","stop_reason":"tangent-complete","method":"tangent","probe":"gas_temp","stat":"final","unit":"K","requirement_id":"final_temperature","requirement_unit":"K","requirement_relation":"at-most","requirement_limit":310.0,"alpha":0.05,"samples_completed":1,"mean":300.0,"standard_error":null,"q05":299.31666348998937,"q95":300.68333651001063,"compliance_prob":1.0,"anytime_cs":null}"#
            ),
            [
                "gas_temp: 300.00 K at the middle of the inputs",
                "nine of ten cases lie between 299.32 K and 300.68 K, if the inputs act linearly",
                "final_temperature: at most 310.00 K: kept in 100 % of the cases, if the inputs act linearly",
            ]
        );
    }

    #[test]
    fn dimensions_become_a_unit() {
        assert_eq!(si_unit("[L=1, M=1, T=-2, Theta=0, I=0, N=0]"), "N");
        assert_eq!(si_unit("[L=2, M=1, T=-3, Theta=0, I=0, N=0]"), "W");
        assert_eq!(si_unit("[L=1, M=0, T=-2, Theta=0, I=0, N=0]"), "m*s^-2");
        assert_eq!(si_unit("[L=0, M=0, T=0, Theta=0, I=0, N=0]"), "");
    }
}
