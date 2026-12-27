//! `frankensim explain <run>` for a run that keeps one result: a scene, a network, a kitchen or another physics command.
//!
//! It shows what was asked, the verdicts that the result records, its figures, and what the result does not claim. All
//! of it is read from the ledger. A result that records no verdict is reported as having none.
//!
//! `frankensim compare <run> <run>` lists what differs between two such results of the same command. It solves nothing.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fs_report::ExplainLevel;

use crate::cli_output::{amount, escape_text, figure};
use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, exit, explain_card, inject_json_field,
    push_json_string, refusal, system_ledger, workflow_ledger,
};

/// The most figures that text output lists; JSON output holds the whole result.
const MAX_FIGURES: usize = 40;
/// The fields in which results record a yes or a no.
const VERDICTS: &[&str] = &[
    "verdict",
    "outcome",
    "passed",
    "within_limit",
    "within_limits",
];
/// What a comparison of two kept results does not say.
const COMPARED_NO_CLAIM: &str =
    "nothing was solved again, and the changes were not held against the errors of the two runs";

/// A finished run as its ledger holds it.
pub(crate) struct KeptRun {
    /// The command that solved it.
    pub(crate) verb: String,
    /// The command line, where the run kept it.
    pub(crate) asked: Option<String>,
    /// The hash of the input.
    pub(crate) input: String,
    /// What the command answered: JSON or text.
    pub(crate) result: String,
    pub(crate) authority: String,
    pub(crate) no_claim: String,
}

/// The rows of a result that hold a verdict, a finding or a number.
#[derive(Default)]
struct Rows {
    verdicts: Vec<(String, String)>,
    findings: Vec<String>,
    figures: Vec<(String, String)>,
}

impl Rows {
    /// The rows of a result in JSON, or the `name=value` lines of one in text. A hash in text is left out: it differs
    /// whenever anything does.
    fn of(run: &KeptRun) -> Self {
        if let Ok(result) = JsonValue::parse(run.result.trim()) {
            let mut rows = Self::read(&result);
            if run.verb == "study"
                && let Some(receipt) = result.get("receipt")
            {
                for key in ["status", "termination", "stop_reason"] {
                    if let Some(value) = receipt.str_field(key) {
                        rows.findings.push(format!("{key}={value}"));
                    }
                }
            }
            return rows;
        }
        let hash = |value: &str| value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit());
        let lines = run.result.lines().filter_map(|line| line.split_once('='));
        Self {
            figures: lines
                .map(|(name, value)| (name.trim().to_owned(), value.trim().to_owned()))
                .filter(|(_, value)| !hash(value))
                .collect(),
            ..Self::default()
        }
    }

    fn read(result: &JsonValue) -> Self {
        let mut rows = Self::default();
        rows.walk(result, "");
        rows
    }

    fn walk(&mut self, value: &JsonValue, path: &str) {
        match value {
            JsonValue::Number { raw, .. } => self.figures.push((path.to_owned(), raw.clone())),
            JsonValue::Object(members) => {
                if let (Some(figure), Some(unit)) = (
                    value.get("value").and_then(JsonValue::number_raw),
                    value.str_field("unit"),
                ) {
                    self.figures
                        .push((path.to_owned(), format!("{figure} {unit}")));
                    return;
                }
                for (name, member) in members {
                    let path = if path.is_empty() {
                        name.clone()
                    } else {
                        format!("{path}.{name}")
                    };
                    match member {
                        JsonValue::Str(text) if VERDICTS.contains(&name.as_str()) => {
                            self.verdicts.push((path, text.clone()));
                        }
                        JsonValue::Bool(yes) if VERDICTS.contains(&name.as_str()) => {
                            self.verdicts.push((path, yes.to_string()));
                        }
                        _ => self.walk(member, &path),
                    }
                }
            }
            JsonValue::Array(items) => {
                for item in items {
                    let name = |key| item.str_field(key);
                    if let (Some(about), Some(message)) = (name("about"), name("message")) {
                        self.findings.push(format!("{about}: {message}"));
                    } else if let Some(code) = name("code") {
                        let subject = name("subject").unwrap_or_default();
                        self.findings
                            .push(format!("{code} {subject}").trim_end().to_owned());
                    } else if let Some(whole) = name("path") {
                        self.walk(item, whole);
                    } else if let Some(label) = ["name", "id", "region"].into_iter().find_map(name)
                    {
                        self.walk(item, &format!("{path}[{label}]"));
                    }
                    // Unnamed rows are fields and histories, which `report` writes out.
                }
            }
            JsonValue::Null | JsonValue::Bool(_) | JsonValue::Str(_) => {}
        }
    }
}

/// Explain a run here if it is one that keeps a single result.
pub(crate) fn explain_path(
    run_id: &str,
    ledger: Option<&Path>,
    level: Option<ExplainLevel>,
    mode: OutputMode,
) -> Option<CommandOutput> {
    if run_id.starts_with("system-") {
        return Some(system_ledger::explain(run_id, ledger, level, mode));
    }
    if workflow_ledger::is_workflow_run_id(run_id) {
        return Some(workflow_ledger::explain(run_id, ledger, level, mode));
    }
    run_id.starts_with("study-").then(|| {
        // The original native UQ format only kept the receipt. Its reader also verifies its producer.
        if run_id.starts_with("study-uq-") {
            return crate::study::export("explain", run_id, ledger, mode);
        }
        let (db, _) = match crate::report::open_export_ledger("explain", run_id, ledger, mode) {
            Ok(pair) => pair,
            Err(err) => return err,
        };
        let path = ledger.expect("open_export_ledger requires the named ledger");
        match crate::study::kept(&db, run_id) {
            Ok(saved) => explain(run_id, &saved.run, path, level, mode),
            Err(why) => {
                let diagnostic = Diagnostic::new(
                    "explain",
                    "cli-explain-study",
                    why,
                    "pass the study run ID and the ledger that retained it",
                )
                .with_subject(run_id);
                refusal(mode, exit::REFUSED, &diagnostic, None)
            }
        }
    })
}

/// Explain a finished run from what it kept.
pub(crate) fn explain(
    run_id: &str,
    run: &KeptRun,
    ledger: &Path,
    level: Option<ExplainLevel>,
    mode: OutputMode,
) -> CommandOutput {
    if let Some(level) = level {
        let mut stdout = run.result.clone();
        if stdout.trim_start().starts_with('{') {
            let mut quoted = String::new();
            push_json_string(&mut quoted, run_id);
            inject_json_field(&mut stdout, "run_id", &quoted);
        } else {
            stdout = format!("run_id={run_id}\n{stdout}");
        }
        let kept = CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        };
        return explain_card::wrap_command_output_as_decision_card(
            &run.verb,
            run.asked.as_deref().unwrap_or(&run.input),
            ledger.to_str(),
            kept,
            level,
            mode,
        );
    }
    let parsed = JsonValue::parse(run.result.trim()).ok();
    let mut rows = parsed.as_ref().map(Rows::read).unwrap_or_default();
    if run.verb == "study"
        && let Some(result) = &parsed
    {
        rows.findings
            .splice(..0, crate::study::findings(result, run_id, ledger));
    }
    let no_claim = parsed
        .as_ref()
        .and_then(|result| result.str_field("no_claim"))
        .unwrap_or(&run.no_claim);
    let stdout = match mode {
        OutputMode::Text => text(run_id, run, parsed.is_some(), &rows, no_claim, ledger),
        OutputMode::Json => json(run_id, run, parsed.is_some(), &rows, no_claim),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

fn text(
    run_id: &str,
    run: &KeptRun,
    is_json: bool,
    rows: &Rows,
    no_claim: &str,
    ledger: &Path,
) -> String {
    let mut out = format!(
        "status=ok\ncommand=explain\nkind=result\nsubject={run_id}\nrun={run_id}\nsolved_by={}\n",
        run.verb
    );
    if let Some(asked) = &run.asked {
        let _ = writeln!(out, "asked={}", escape_text(asked));
    }
    let _ = writeln!(out, "input={}", run.input);
    if rows.verdicts.is_empty() {
        out.push_str("verdict=none: this result records no pass or fail\n");
    }
    for (name, verdict) in &rows.verdicts {
        let _ = writeln!(out, "verdict {name}={}", escape_text(verdict));
    }
    for finding in &rows.findings {
        let _ = writeln!(out, "finding={}", escape_text(finding));
    }
    for (name, figure) in rows.figures.iter().take(MAX_FIGURES) {
        let _ = writeln!(out, "{}={}", escape_text(name), escape_text(figure));
    }
    if rows.figures.len() > MAX_FIGURES {
        let _ = writeln!(
            out,
            "more={} figures: `frankensim report {run_id} {}` writes out the whole result",
            rows.figures.len() - MAX_FIGURES,
            ledger.display()
        );
    }
    let _ = writeln!(out, "authority={}", escape_text(&run.authority));
    let _ = writeln!(out, "no_claim={}", escape_text(no_claim));
    if !is_json {
        let _ = write!(out, "\n{}", run.result);
    }
    out
}

fn json(run_id: &str, run: &KeptRun, is_json: bool, rows: &Rows, no_claim: &str) -> String {
    let quote = |text: &str| {
        let mut quoted = String::new();
        push_json_string(&mut quoted, text);
        quoted
    };
    let verdicts: Vec<String> = rows
        .verdicts
        .iter()
        .map(|(name, verdict)| {
            format!(
                "{{\"name\":{},\"verdict\":{}}}",
                quote(name),
                quote(verdict)
            )
        })
        .collect();
    let findings: Vec<String> = rows.findings.iter().map(|finding| quote(finding)).collect();
    format!(
        "{{\"schema\":{},\"command\":\"explain\",\"kind\":\"result\",\"status\":\"ok\",\"subject\":{id},\"run\":{id},\"solved_by\":{},\"asked\":{},\"input\":{},\"verdicts\":[{}],\"findings\":[{}],\"authority\":{},\"no_claim\":{},\"result\":{}}}\n",
        quote(RESULT_SCHEMA),
        quote(&run.verb),
        run.asked
            .as_deref()
            .map_or_else(|| "null".to_owned(), quote),
        quote(&run.input),
        verdicts.join(","),
        findings.join(","),
        quote(&run.authority),
        quote(no_claim),
        if is_json {
            run.result.trim().to_owned()
        } else {
            quote(&run.result)
        },
        id = quote(run_id),
    )
}

/// A row that differs between two results; `None` where one has no such row.
struct Change {
    name: String,
    left: Option<String>,
    right: Option<String>,
}

impl Change {
    /// Both numbers and their unit, if they are numbers of one unit.
    fn numbers(&self) -> Option<(f64, f64, &str)> {
        let read = |figure: &str| -> Option<f64> {
            let number: f64 = figure.split(' ').next()?.parse().ok()?;
            number.is_finite().then_some(number)
        };
        let unit = |figure: &'_ str| {
            figure
                .split_once(' ')
                .map_or("", |(_, unit)| unit)
                .to_owned()
        };
        let (left, right) = (self.left.as_deref()?, self.right.as_deref()?);
        (unit(left) == unit(right)).then_some(())?;
        let unit = left.split_once(' ').map_or("", |(_, unit)| unit);
        Some((read(left)?, read(right)?, unit))
    }

    fn line(&self) -> String {
        let Some((left, right, unit)) = self.numbers() else {
            let side = |side: &Option<String>| side.as_deref().map_or("none".into(), escape_text);
            return format!("{} -> {}", side(&self.left), side(&self.right));
        };
        let signed =
            |value: f64| format!("{}{}", if value > 0.0 { "+" } else { "" }, figure(value));
        let share = if left == 0.0 {
            String::new()
        } else {
            format!(", {} %", signed((right - left) / left.abs() * 100.0))
        };
        format!(
            "{} -> {} ({}{share})",
            amount(left, unit),
            amount(right, unit),
            signed(right - left)
        )
    }
}

/// Rows by name, in their order. A number that a result writes again under the same name, with its unit, is one row. A
/// row of the same name with another number is a row of its own.
fn by_name(rows: &[(String, String)]) -> Vec<(String, String)> {
    let number = |figure: &str| figure.split(' ').next().unwrap_or_default().to_owned();
    let mut all: Vec<(String, String)> = Vec::new();
    let mut places: BTreeMap<String, usize> = BTreeMap::new();
    for (name, figure) in rows {
        let mut key = name.clone();
        let mut copies = 1;
        while let Some(at) = places.get(&key).copied() {
            if number(&all[at].1) == number(figure) {
                break;
            }
            copies += 1;
            key = format!("{name}#{copies}");
        }
        if let Some(at) = places.get(&key).copied() {
            all[at].1.clone_from(figure);
        } else {
            places.insert(key.clone(), all.len());
            all.push((key, figure.clone()));
        }
    }
    all
}

/// The rows that differ: those of the first result in its order, then those that only the second has.
fn changes(left: &[(String, String)], right: &[(String, String)]) -> Vec<Change> {
    let held =
        |rows: &[(String, String)]| -> BTreeMap<String, String> { rows.iter().cloned().collect() };
    let (first, second) = (held(left), held(right));
    let mut all: Vec<Change> = left
        .iter()
        .filter(|(name, figure)| second.get(name) != Some(figure))
        .map(|(name, figure)| Change {
            name: name.clone(),
            left: Some(figure.clone()),
            right: second.get(name).cloned(),
        })
        .collect();
    all.extend(
        right
            .iter()
            .filter(|(name, _)| !first.contains_key(name))
            .map(|(name, figure)| Change {
                name: name.clone(),
                left: None,
                right: Some(figure.clone()),
            }),
    );
    all
}

/// List what differs between two finished runs of one command.
pub(crate) fn compare(ids: [&str; 2], runs: &[KeptRun; 2], mode: OutputMode) -> CommandOutput {
    let [left, right] = runs;
    let subject = format!("{}..{}", ids[0], ids[1]);
    if left.verb != right.verb {
        let diagnostic = Diagnostic::new(
            "compare",
            "cli-compare-kind-mismatch",
            format!(
                "`{}` solved the first run and `{}` the second, and their results hold different figures",
                left.verb, right.verb
            ),
            "compare two runs of the same command",
        )
        .with_subject(subject);
        return refusal(mode, exit::REFUSED, &diagnostic, None);
    }
    let [first, second] = [left, right].map(Rows::of);
    let [old, new] = [&first, &second].map(|rows| by_name(&rows.figures));
    let figures = changes(&old, &new);
    let verdicts = changes(&by_name(&first.verdicts), &by_name(&second.verdicts));
    let only = |rows: &Rows, other: &Rows| -> Vec<String> {
        let gone = |finding: &&String| !other.findings.contains(finding);
        rows.findings.iter().filter(gone).cloned().collect()
    };
    let findings = [only(&first, &second), only(&second, &first)];
    let changed =
        !(figures.is_empty() && verdicts.is_empty() && findings.iter().all(Vec::is_empty));
    let same_input = left.input == right.input;
    let stdout = match mode {
        OutputMode::Text => {
            let mut out = format!(
                "status=ok\ncommand=compare\nkind=result\nsubject={subject}\nleft_run={}\nright_run={}\nsolved_by={}\n\
                 same_input={same_input}\nchanged={changed}\nchanged_figures={} of {}\n",
                ids[0],
                ids[1],
                left.verb,
                figures.len(),
                old.len().max(new.len())
            );
            for change in &verdicts {
                let _ = writeln!(
                    out,
                    "verdict {}={}",
                    escape_text(&change.name),
                    change.line()
                );
            }
            for (side, findings) in ["first", "second"].iter().zip(&findings) {
                for finding in findings {
                    let _ = writeln!(out, "only the {side} run finds={}", escape_text(finding));
                }
            }
            for change in figures.iter().take(MAX_FIGURES) {
                let _ = writeln!(out, "{}={}", escape_text(&change.name), change.line());
            }
            if figures.len() > MAX_FIGURES {
                let _ = writeln!(
                    out,
                    "more={} changed figures: `frankensim --json compare` lists them all",
                    figures.len() - MAX_FIGURES
                );
            }
            let _ = writeln!(out, "no_claim={COMPARED_NO_CLAIM}");
            if let Some(words) = crate::run_answer::bills(&left.result, &right.result) {
                let _ = writeln!(out, "result\n  {words}");
            }
            out
        }
        OutputMode::Json => {
            let quote = |text: &str| {
                let mut quoted = String::new();
                push_json_string(&mut quoted, text);
                quoted
            };
            let side = |side: &Option<String>| side.as_deref().map_or("null".to_owned(), quote);
            let rows = |changes: &[Change]| {
                let rows: Vec<String> = changes
                    .iter()
                    .map(|change| {
                        let delta = change.numbers().map(|(left, right, _)| right - left);
                        format!(
                            "{{\"name\":{},\"left\":{},\"right\":{},\"delta\":{}}}",
                            quote(&change.name),
                            side(&change.left),
                            side(&change.right),
                            delta.map_or("null".to_owned(), |delta| format!("{delta:?}"))
                        )
                    })
                    .collect();
                rows.join(",")
            };
            let list = |findings: &[String]| {
                let quoted: Vec<String> = findings.iter().map(|finding| quote(finding)).collect();
                quoted.join(",")
            };
            format!(
                "{{\"schema\":{},\"command\":\"compare\",\"kind\":\"result\",\"status\":\"ok\",\"subject\":{},\
                 \"left_run\":{},\"right_run\":{},\"solved_by\":{},\"same_input\":{same_input},\"changed\":{changed},\
                 \"figures\":[{}],\"verdicts\":[{}],\"findings\":{{\"left_only\":[{}],\"right_only\":[{}]}},\"no_claim\":{}}}\n",
                quote(RESULT_SCHEMA),
                quote(&subject),
                quote(ids[0]),
                quote(ids[1]),
                quote(&left.verb),
                rows(&figures),
                rows(&verdicts),
                list(&findings[0]),
                list(&findings[1]),
                quote(COMPARED_NO_CLAIM)
            )
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_results_of_one_command_are_compared_by_what_differs() {
        let result = |bill: f64, passed: bool, flags: &str| {
            kept(&format!(
                "{{\"bill\":{{\"total\":{bill:?},\"days\":26}},\"metrics\":[{{\"path\":\"bill.total\",\"unit\":\"$\",\
                 \"value\":{bill:?}}}],\"limit\":{{\"passed\":{passed}}},\"flags\":[{flags}]}}"
            ))
        };
        let runs = [
            result(624.9, false, ""),
            result(407.5, true, "{\"code\":\"SHORT\",\"subject\":\"hood-1\"}"),
        ];
        let out = compare(["a", "b"], &runs, OutputMode::Text);
        assert_eq!(out.exit_code, exit::SUCCESS);
        for line in [
            "same_input=true",
            "changed=true",
            "changed_figures=1 of 2",
            "verdict limit.passed=false -> true",
            "only the second run finds=SHORT hood-1",
            "bill.total=624.9 $ -> 407.5 $ (-217.4, -34.79 %)",
        ] {
            assert!(
                out.stdout.lines().any(|row| row == line),
                "{line} in {}",
                out.stdout
            );
        }
        let json = compare(["a", "b"], &runs, OutputMode::Json).stdout;
        let json = JsonValue::parse(json.trim()).unwrap();
        let figures = json.get("figures").and_then(JsonValue::as_array).unwrap();
        assert_eq!(figures.len(), 1);
        assert!((figures[0].f64_field("delta").unwrap() + 217.4).abs() < 1e-9);

        let same = compare(
            ["a", "a"],
            &[result(1.0, true, ""), result(1.0, true, "")],
            OutputMode::Text,
        );
        assert!(
            same.stdout
                .contains("changed=false\nchanged_figures=0 of 2\n"),
            "{}",
            same.stdout
        );
    }

    #[test]
    fn two_kitchens_end_with_their_bills_in_words() {
        let bill = |total: f64| {
            kept(&format!(
                "{{\"bill\":{{\"currency\":\"USD\",\"month\":{{\"total_cost\":{total:?}}}}}}}"
            ))
        };
        for (after, says) in [
            (407.5, "goes from 625 $ to 408 $, 217 $ less"),
            (700.0, "goes from 625 $ to 700 $, 75 $ more"),
            (624.9, "stays at 625 $"),
        ] {
            let out = compare(["a", "b"], &[bill(624.9), bill(after)], OutputMode::Text).stdout;
            assert!(
                out.ends_with(&format!("\nresult\n  the month's bill {says}\n")),
                "{out}"
            );
        }
    }

    #[test]
    fn results_in_text_are_compared_line_by_line_and_other_commands_not_at_all() {
        let hash = "0f".repeat(32);
        let runs = [
            kept(&format!("flow_m3_s=0.0125\nmode=laminar\nreceipt={hash}\n")),
            kept(&format!(
                "flow_m3_s=0.015\nmode=turbulent\nreceipt={}\n",
                "1e".repeat(32)
            )),
        ];
        let out = compare(["a", "b"], &runs, OutputMode::Text).stdout;
        assert!(
            out.contains("\nflow_m3_s=0.0125 -> 0.015 (+0.0025, +20 %)\n"),
            "{out}"
        );
        assert!(out.contains("\nmode=laminar -> turbulent\n"), "{out}");
        assert!(!out.contains("receipt"), "{out}");
        let [one, mut other] = runs;
        other.verb = "kitchen-run".to_owned();
        let refused = compare(["a", "b"], &[one, other], OutputMode::Text);
        assert_eq!(refused.exit_code, exit::REFUSED);
        assert!(
            refused.stderr.contains("cli-compare-kind-mismatch"),
            "{}",
            refused.stderr
        );
    }

    fn kept(result: &str) -> KeptRun {
        KeptRun {
            verb: "cooling-network".to_owned(),
            asked: Some("frankensim cooling-network fan.json".to_owned()),
            input: "ab12".to_owned(),
            result: result.to_owned(),
            authority: "Estimated".to_owned(),
            no_claim: "the receipt's own words".to_owned(),
        }
    }

    fn said(result: &str, mode: OutputMode) -> String {
        let out = explain("verb-x", &kept(result), Path::new("my.db"), None, mode);
        assert_eq!(out.exit_code, exit::SUCCESS);
        out.stdout
    }

    #[test]
    fn a_result_is_explained_by_its_verdicts_figures_and_limits() {
        let result = r#"{"objective":{"kind":"max","value_k":301.69},"walls":[{"region":"first","mean_k":300.5}],
            "metrics":[{"path":"layout.width","unit":"mm","value":4880}],"flags":[{"code":"SHORT","subject":"hood-1"}],
            "history":[1,2,3],"limit":{"passed":false},"no_claim":"one mesh only"}"#;
        let text = said(result, OutputMode::Text);
        for line in [
            "solved_by=cooling-network",
            "asked=frankensim cooling-network fan.json",
            "verdict limit.passed=false",
            "finding=SHORT hood-1",
            "objective.value_k=301.69",
            "walls[first].mean_k=300.5",
            "layout.width=4880 mm",
            "authority=Estimated",
            "no_claim=one mesh only",
        ] {
            assert!(text.lines().any(|row| row == line), "{line} in {text}");
        }
        assert!(!text.contains("history"), "{text}");
        let json = JsonValue::parse(said(result, OutputMode::Json).trim()).unwrap();
        assert_eq!(
            json.path(&["result", "objective", "value_k"])
                .and_then(JsonValue::number_raw),
            Some("301.69")
        );
    }

    #[test]
    fn no_verdict_is_invented_for_a_result_without_one() {
        let text = said(r#"{"time_s":3}"#, OutputMode::Text);
        assert!(text.contains("verdict=none"), "{text}");
        assert!(text.contains("no_claim=the receipt's own words"), "{text}");
        let plain = said("t = 3 s\nspeed 1 m/s\n", OutputMode::Text);
        assert!(plain.ends_with("\nt = 3 s\nspeed 1 m/s\n"), "{plain}");
    }
}
