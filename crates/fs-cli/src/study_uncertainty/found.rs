//! What a native study found, for the person who started it.
//!
//! The lines and the JSON members come from the report that the run stored. Nothing is computed
//! again, so a study that is started twice or read back from its ledger says the same each time.

use std::fmt::Write as _;
use std::path::Path;

use fs_ledger::Ledger;

use super::{J, linked, parse, quoted};
use crate::cli_output::{amount, figure};

pub(super) struct Found {
    lines: Vec<String>,
    /// The stored numbers behind the lines, in their stored spelling.
    members: Vec<(&'static str, String)>,
    run: String,
    ledger: String,
}

impl Found {
    /// `None` when the receipt names no report that can be read.
    pub(super) fn read(ledger: &Ledger, path: &Path, run: &str, receipt: &str) -> Option<Self> {
        let receipt = parse(receipt.as_bytes()).ok()?;
        let report = linked(ledger, &receipt, "report_json", "study-report-json").ok()?;
        let mut found = Self {
            lines: Vec::new(),
            members: Vec::new(),
            run: run.to_owned(),
            ledger: path.display().to_string(),
        };
        found.fill(&parse(&report).ok()?);
        Some(found)
    }

    pub(super) fn text(&self) -> String {
        let mut out = String::from("result\n");
        for line in &self.lines {
            let _ = writeln!(out, "  {line}");
        }
        let _ = writeln!(
            out,
            "  the figures behind it: frankensim report {} {}",
            self.run, self.ledger
        );
        out
    }

    /// `,"result":{...}`, for the end of the study's JSON record.
    pub(super) fn json(&self) -> String {
        let members = self
            .members
            .iter()
            .map(|(key, value)| format!("{key:?}:{value}"))
            .collect::<Vec<_>>()
            .join(",");
        format!(",\"result\":{{{members}}}")
    }

    /// Keep one stored scalar for the JSON record and return it when it is a number.
    fn keep(&mut self, key: &'static str, value: Option<&J>) -> Option<f64> {
        let value = value?;
        if let Some(raw) = value.number_raw() {
            self.members.push((key, raw.to_owned()));
        } else if let Some(text) = value.as_str() {
            self.members.push((key, quoted(text)));
        }
        value.as_f64()
    }

    fn fill(&mut self, report: &J) {
        self.keep("status", report.get("status"));
        self.keep("termination", report.get("termination"));
        let termination = report.str_field("termination").unwrap_or("unfinished");
        if let Some(why) = report.str_field("failure") {
            self.keep("failure", report.get("failure"));
            self.lines.push(format!("stopped: {why}"));
        } else if report.str_field("status") == Some("refused") {
            self.lines
                .push(format!("stopped: {}", termination.replace('-', " ")));
        }
        let system = report.str_field("driver") == Some(super::system::DRIVER);
        if system {
            for key in [
                "method",
                "seed",
                "replicates",
                "samples_per_replicate",
                "inputs",
                "probes",
                "samples_evaluated",
                "samples_planned",
                "samples",
                "statistics",
                "scope",
            ] {
                if let Some(value) = report.get(key) {
                    self.members
                        .push((key, crate::cht_command::study::json_text(value)));
                }
            }
            if let Some(summary) = report.str_field("summary") {
                self.lines.extend(summary.lines().map(str::to_owned));
            }
        } else if report.get("selected").is_some() {
            self.design(report);
        } else {
            self.samples(report);
        }
        if matches!(
            report.str_field("status"),
            Some("budget-exhausted" | "cancelled")
        ) {
            let count = |keys: [&str; 2]| {
                let value = keys.into_iter().find_map(|key| report.f64_field(key));
                value.map_or_else(|| "?".into(), figure)
            };
            let done = format!(
                "not finished: {} of {} solves are done",
                count(["samples_evaluated", "evaluations_completed"]),
                count(["samples_planned", "evaluations_planned"])
            );
            // A resumed study keeps the limits of its file, so only the other stops can go on.
            self.lines.push(match termination {
                "wall-budget" if system => {
                    format!("{done}. Increase `wall_s` in the study file and start again")
                }
                "wall-budget" => format!(
                    "{done}, and the time that the file allows is used up; raise its `:wall-time` and start the study again"
                ),
                "lifetime-sample-budget" | "lifetime-evaluation-budget" => {
                    format!("{done}, and the file allows no more")
                }
                _ => format!(
                    "{done}; to go on: frankensim study --resume {} {}",
                    self.run, self.ledger
                ),
            });
        }
    }

    /// A search for the best power, fan speed or schedule amplitude under a temperature limit.
    fn design(&mut self, report: &J) {
        let kinds = [
            (
                "power_w",
                "power_region",
                "bracket_width_w",
                " W",
                "power",
                "highest",
            ),
            (
                "fan_speed_ratio",
                "fan_bank",
                "bracket_width_ratio",
                "",
                "fan speed ratio",
                "lowest",
            ),
            (
                "power_schedule_scale",
                "schedule_region",
                "bracket_width_scale",
                " times the declared schedule",
                "power",
                "highest",
            ),
        ];
        let Some((key, place, width, unit, name, end)) = kinds
            .into_iter()
            .find(|(_, place, ..)| report.get(place).is_some())
        else {
            return;
        };
        let region = report.str_field("temperature_region").unwrap_or("?");
        self.keep("temperature_region", report.get("temperature_region"));
        self.keep(place, report.get(place));
        let limit = self.keep("temperature_limit_k", report.get("temperature_limit_k"));
        let limit = limit.map_or_else(|| "its limit".into(), |k| amount(k, "K"));
        let chosen = report.path(&["selected", key]);
        let reached = report.path(&["selected", "temperature_k"]);
        let (Some(value), Some(reached)) =
            (self.keep(key, chosen), self.keep("temperature_k", reached))
        else {
            if report
                .get("history")
                .and_then(J::as_array)
                .is_some_and(|h| !h.is_empty())
            {
                self.lines.push(format!(
                    "nothing tried so far keeps {region} at or below {limit}"
                ));
            }
            return;
        };
        self.lines.push(format!(
            "{name} of {}: {}{unit}, the {end} tried that keeps {region} at or below {limit}; it reaches {}",
            report.str_field(place).unwrap_or("?"),
            figure(value),
            amount(reached, "K")
        ));
        let cases = self.keep("cases_per_candidate", report.get("cases_per_candidate"));
        self.keep(
            "selected_operating_case",
            report.get("selected_operating_case"),
        );
        if let (Some(cases), Some(worst)) = (cases, report.str_field("selected_operating_case")) {
            self.lines.push(format!(
                "that is in {worst}, the hottest of the {} operating cases in the file",
                figure(cases)
            ));
        }
        if matches!(
            report.str_field("termination"),
            Some("minimum-feasible" | "maximum-feasible")
        ) {
            self.lines.push(
                "that is the end of the range the study allows; the limit does not stop it there"
                    .into(),
            );
        }
        if let Some(width) = self.keep(width, report.get(width)) {
            self.lines.push(format!(
                "the next value tried, {}{unit} away, is too hot",
                figure(width)
            ));
        }
    }

    /// Solves at drawn inputs: their mean, their share below the limit, and what moves them.
    fn samples(&mut self, report: &J) {
        let name = match report.str_field("qoi") {
            Some("temperature-peak") => "highest temperature at any time",
            _ => "highest temperature",
        };
        self.keep("qoi", report.get("qoi"));
        let limit = self.keep("temperature_limit_k", report.get("temperature_limit_k"));
        let limit = limit.map_or_else(|| "the limit".into(), |k| amount(k, "K"));
        let solves = self.keep("samples_evaluated", report.get("samples_evaluated"));
        let solves = solves.map_or_else(|| "the".into(), figure);

        if let Some(mean) = self.keep("mean_k", report.path(&["statistics", "mean_k"])) {
            let stored = |key| report.path(&["statistics", key]);
            let error = self.keep(
                "sampling_standard_error_k",
                stored("sampling_standard_error_k"),
            );
            self.mean(name, mean, &solves, error);
            if let Some(spread) = self.keep("std_dev_k", stored("std_dev_k")) {
                self.lines.push(format!(
                    "spread of the solves: standard deviation {} K",
                    figure(spread)
                ));
            }
            let share = stored("empirical_probability_of_compliance");
            if let Some(share) = self.keep("empirical_probability_of_compliance", share) {
                self.lines.push(format!(
                    "at or below {limit} in {} % of the solves",
                    figure(100.0 * share)
                ));
            }
        }
        for method in ["lhs", "qmc"] {
            let stored = |of, key| report.path(&[method, of, key]);
            let Some(mean) = self.keep("mean_k", stored("estimate", "mean_k")) else {
                continue;
            };
            let error = self.keep(
                "sampling_standard_error_k",
                stored("estimate", "sampling_standard_error_k"),
            );
            let used = report.path(&[method, "samples_in_estimate"]);
            let used = used
                .and_then(J::as_f64)
                .map_or_else(|| "the".into(), figure);
            self.mean(name, mean, &used, error);
            let share = stored("compliance_estimate", "probability_of_compliance");
            if let Some(share) = self.keep("probability_of_compliance", share) {
                self.lines.push(format!(
                    "at or below {limit} in an estimated {} % of cases",
                    figure(100.0 * share)
                ));
            }
        }
        let controlled = |key| report.path(&["mean_control", "estimate", key]);
        if let Some(mean) = self.keep("controlled_mean_k", controlled("controlled_mean_k")) {
            let key = "controlled_standard_error_k";
            let error = self.keep(key, controlled(key));
            self.lines.push(format!(
                "the same mean without the scatter that the inputs explain: {}{}",
                amount(mean, "K"),
                scatter(error)
            ));
        }
        if self.members.iter().any(|(key, _)| key.ends_with("mean_k")) {
            self.lines.push(
                "a standard error counts the drawing of the inputs, not the mesh and not the model"
                    .into(),
            );
        }
        self.decision(report, &limit, &solves);
        self.effects(report, name);
    }

    fn mean(&mut self, name: &str, mean: f64, solves: &str, error: Option<f64>) {
        self.lines.push(format!(
            "{name}: {}, the mean of {solves} solves{}",
            amount(mean, "K"),
            scatter(error)
        ));
    }

    /// The stored decision on a required probability. Undecided is neither a yes nor a no.
    fn decision(&mut self, report: &J, limit: &str, solves: &str) {
        let Some(stored) = report.get("compliance") else {
            return;
        };
        self.keep("decision", stored.get("decision"));
        let required = self.keep("required_probability", stored.get("required_probability"));
        let seen = stored.get("empirical_probability_of_compliance");
        let seen = self.keep("empirical_probability_of_compliance", seen);
        let (Some(required), Some(seen)) = (required, seen) else {
            return;
        };
        let answer = match stored.str_field("decision") {
            Some("meets-probability-target") => "yes".to_owned(),
            Some("below-probability-target") => "no".to_owned(),
            _ => match stored.f64_field("min_decision_samples") {
                Some(least)
                    if stored
                        .f64_field("samples_evaluated")
                        .is_some_and(|n| n < least) =>
                {
                    format!(
                        "not decided, the study asks for {} solves at least",
                        figure(least)
                    )
                }
                _ => "not decided by so many solves".to_owned(),
            },
        };
        self.lines.push(format!(
            "at or below {limit} in {} % of {solves} solves, and it has to be {} % of cases: {answer}",
            figure(100.0 * seen),
            figure(100.0 * required)
        ));
        let bounds = stored
            .get("probability_confidence_sequence")
            .and_then(J::as_array);
        if let (Some([low, high]), Some(alpha)) = (bounds, stored.f64_field("alpha"))
            && let (Some(low), Some(high)) = (
                self.keep("probability_low", Some(low)),
                self.keep("probability_high", Some(high)),
            )
        {
            self.lines.push(format!(
                "the share over all cases lies between {} and {} %, with {} % confidence",
                // Rounded outward, so that the printed range is not narrower than the stored one.
                (1000.0 * low).floor() / 10.0,
                (1000.0 * high).ceil() / 10.0,
                figure(100.0 * (1.0 - alpha))
            ));
        }
    }

    /// Sobol indices, the input that matters most first.
    fn effects(&mut self, report: &J, name: &str) {
        let effects = report.path(&["sensitivity", "estimate", "effects"]);
        let Some(effects) = effects.and_then(J::as_array) else {
            return;
        };
        let mut rows = effects
            .iter()
            .filter_map(|e| {
                Some((
                    e.str_field("parameter")?,
                    e.str_field("entity")?,
                    e.f64_field("total_order")?,
                    e.f64_field("first_order")?,
                ))
            })
            .collect::<Vec<_>>();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        self.lines.push(format!(
            "share of the variance of the {name} that each input makes:"
        ));
        for (parameter, entity, total, alone) in &rows {
            self.lines.push(format!(
                "  {parameter} of {entity}: {} in all, {} by itself",
                figure(*total),
                figure(*alone)
            ));
        }
        let rows = rows.iter().map(|(parameter, entity, total, alone)| {
            format!(
                "{{\"parameter\":{},\"entity\":{},\"total_order\":{total:?},\"first_order\":{alone:?}}}",
                quoted(parameter),
                quoted(entity)
            )
        });
        let rows = rows.collect::<Vec<_>>().join(",");
        self.members.push(("effects", format!("[{rows}]")));
    }
}

/// The standard error of a mean. A control that explains all the scatter leaves only rounding.
fn scatter(error: Option<f64>) -> String {
    match error {
        Some(error) if error < 1e-6 => ", standard error below 0.000001 K".into(),
        Some(error) => format!(", standard error {} K", figure(error)),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(report: &str) -> Found {
        let mut found = Found {
            lines: Vec::new(),
            members: Vec::new(),
            run: "study-1".into(),
            ledger: "x.db".into(),
        };
        found.fill(&parse(report.as_bytes()).expect("json"));
        parse(format!("{{\"a\":1{}}}", found.json()).as_bytes()).expect("the members are JSON");
        found
    }

    #[test]
    fn an_undecided_probability_is_not_called_a_yes() {
        let report = |decision: &str| {
            format!(
                "{{\"status\":\"completed\",\"qoi\":\"temperature-max\",\"samples_evaluated\":16,\"temperature_limit_k\":350,\"statistics\":null,\"failure\":null,\"compliance\":{{\"required_probability\":0.9,\"alpha\":0.05,\"empirical_probability_of_compliance\":1,\"probability_confidence_sequence\":[0.71,1],\"decision\":{decision:?}}}}}"
            )
        };
        let undecided = found(&report("indeterminate"));
        assert_eq!(
            undecided.lines,
            [
                "at or below 350.00 K in 100 % of 16 solves, and it has to be 90 % of cases: not decided by so many solves",
                "the share over all cases lies between 71 and 100 %, with 95 % confidence",
            ]
        );
        assert!(undecided.json().contains("\"decision\":\"indeterminate\""));
        assert!(found(&report("meets-probability-target")).lines[0].ends_with(": yes"));
        assert!(found(&report("below-probability-target")).lines[0].ends_with(": no"));
    }

    /// The numbers of `examples/native-uncertainty/compliance.fsim` when its time ran out: the range
    /// clears the target, but the study wants 8 solves and has 7.
    #[test]
    fn too_few_solves_are_the_reason_that_is_given() {
        let early = found(
            r#"{"status":"budget-exhausted","termination":"wall-budget","qoi":"temperature-max","samples_evaluated":7,"samples_planned":32,"temperature_limit_k":348.15,"statistics":null,"failure":null,"compliance":{"required_probability":0.5,"alpha":0.05,"min_decision_samples":8,"samples_evaluated":7,"empirical_probability_of_compliance":1,"probability_confidence_sequence":[0.5213828761341972,1],"decision":"indeterminate"}}"#,
        );
        assert!(early.lines[0].ends_with(": not decided, the study asks for 8 solves at least"));
    }

    /// The numbers of `examples/native-uncertainty/mean-control.fsim`.
    #[test]
    fn a_control_that_explains_all_the_scatter_does_not_claim_an_exact_answer() {
        let mean = found(
            r#"{"status":"completed","termination":"fixed-sample-count","qoi":"temperature-max","samples_evaluated":8,"samples_planned":8,"temperature_limit_k":348.15,"failure":null,"statistics":{"mean_k":296.5868561942024,"std_dev_k":2.073257187252873,"sampling_standard_error_k":0.7330071081251271,"empirical_probability_of_compliance":1},"mean_control":{"estimate":{"controlled_mean_k":297.2131203036451,"controlled_standard_error_k":8.818895352315945e-15}}}"#,
        );
        assert_eq!(
            mean.lines[3..],
            [
                "the same mean without the scatter that the inputs explain: 297.21 K, standard error below 0.000001 K",
                "a standard error counts the drawing of the inputs, not the mesh and not the model",
            ]
        );
    }

    #[test]
    fn a_design_names_the_value_the_limit_and_the_next_one_that_fails() {
        let report = |selected: &str, width: &str| {
            format!(
                "{{\"status\":\"completed\",\"power_region\":\"chip\",\"temperature_region\":\"sink\",\"temperature_limit_k\":345.5,\"selected\":{selected},\"bracket_width_w\":{width},\"history\":[{{}}],\"failure\":null}}"
            )
        };
        let one = found(&report(
            "{\"power_w\":12.25,\"temperature_k\":345.31}",
            "0.125",
        ));
        assert_eq!(
            one.lines,
            [
                "power of chip: 12.25 W, the highest tried that keeps sink at or below 345.50 K; it reaches 345.31 K",
                "the next value tried, 0.125 W away, is too hot",
            ]
        );
        assert!(one.json().contains("\"power_w\":12.25"));
        let none = found(&report("null", "null"));
        assert_eq!(
            none.lines,
            ["nothing tried so far keeps sink at or below 345.50 K"]
        );
    }

    /// The numbers of `examples/native-uncertainty/fan-case-design.fsim`.
    #[test]
    fn a_design_at_the_end_of_its_range_says_so_and_names_the_worst_case() {
        let fan = found(
            "{\"status\":\"completed\",\"termination\":\"minimum-feasible\",\"fan_bank\":\"bank\",\"temperature_region\":\"metal\",\"temperature_limit_k\":348.15,\"selected\":{\"fan_speed_ratio\":0.6,\"temperature_k\":312.65540053060505},\"cases_per_candidate\":2,\"selected_operating_case\":\"warm-rated-load\",\"bracket_width_ratio\":null,\"history\":[{}],\"failure\":null}",
        );
        assert_eq!(
            fan.lines,
            [
                "fan speed ratio of bank: 0.6, the lowest tried that keeps metal at or below 348.15 K; it reaches 312.66 K",
                "that is in warm-rated-load, the hottest of the 2 operating cases in the file",
                "that is the end of the range the study allows; the limit does not stop it there",
            ]
        );
    }

    #[test]
    fn an_unfinished_study_says_what_can_be_done() {
        let stopped = |termination: &str| {
            found(&format!(
                "{{\"status\":\"budget-exhausted\",\"termination\":{termination:?},\"qoi\":\"temperature-max\",\"samples_evaluated\":7,\"samples_planned\":8,\"temperature_limit_k\":350,\"statistics\":null,\"failure\":null}}"
            ))
            .lines
        };
        assert_eq!(
            stopped("invocation-sample-budget"),
            [
                "not finished: 7 of 8 solves are done; to go on: frankensim study --resume study-1 x.db"
            ]
        );
        // Resuming is refused once the time of the file is used up.
        let spent = stopped("wall-budget");
        assert!(spent[0].ends_with("raise its `:wall-time` and start the study again"));
        assert!(!spent[0].contains("--resume"));
    }
}
