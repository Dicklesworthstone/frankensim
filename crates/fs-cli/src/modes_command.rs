//! Natural frequencies, damping and shapes of a measured part, as [`fs_modalid::survey`] finds them.
//!
//! `frankensim modes <responses.csv> [<expected.csv>] [--from <Hz>] [--to <Hz>]` reads what a hammer or shaker test
//! measured, line by line: the answer of many points to one force, or of one point to a force at many. The first row
//! names the columns, `frequency_hz` and then `<point>_re,<point>_im` for each point, so that a table of sizes and phases
//! cannot be taken for one of real and imaginary parts. Nobody has to say how many modes there are. A table of expected
//! modes, one per row, is set beside the measured ones: by the likeness of the shapes where it has a column for every
//! point, by frequency where it has none.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_math::c64::C64;
use fs_modalid::survey::{ClimbEnd, Survey, SurveyOptions, survey};
use fs_modalid::{
    FrfData, ModalIdError, Mode, ModeCompareOptions, ModeTableComparison, compare_mode_tables,
};

use crate::cli_output::figure;
use crate::csv_table;
use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) const USAGE: &str = "frankensim modes <responses.csv> [<expected.csv>] [--from <Hz>] [--to <Hz>] [--ledger <ledger.db>]";
const NO_CLAIM: &str = "Spreads measure sensitivity to selecting even or odd frequency lines. They give no confidence \
                        level and cannot reveal common biases from calibration, support or sensor mass. Coincident modes \
                        appear as one. Pole selection thresholds were fitted to one aluminium plate";
const TAU: f64 = std::f64::consts::TAU;
/// Two shapes belong together from this likeness on (modal assurance criterion, 1 for equal shapes).
const ALIKE: f64 = 0.7;
/// Without shapes, two frequencies belong together up to this distance in cents: 5 %.
const NEAR_CENTS: f64 = 84.5;

/// Exit code, what is wrong, and what to do about it.
/// The exit code, which of the two files it is about, what is wrong and what to do.
type Refusal = (u8, usize, String, &'static str);

const LAYOUT: &str = "write one row per frequency under a first row like `frequency_hz,a_re,a_im,b_re,b_im`, as in \
                      examples/modes/plate.csv";
const EXPECTED_LAYOUT: &str = "write one row per mode under a first row `frequency_hz` or `frequency_hz,a,b` with a \
                               column for every point of the responses, as in examples/modes/plate-theory.csv";

/// The names of the columns and, for every row, its line in the file and its numbers.
type Table = (Vec<String>, Vec<(usize, Vec<f64>)>);

fn table(text: &str) -> Result<Table, String> {
    let (names, rows) = csv_table::rows(text)?;
    if names[0] != "frequency_hz" {
        return Err(format!(
            "the first row must name the columns and begin with `frequency_hz`, not `{}`",
            names[0]
        ));
    }
    let mut numbers = Vec::with_capacity(rows.len());
    for (line, fields) in rows {
        let mut row = Vec::with_capacity(fields.len());
        for (field, name) in fields.iter().zip(&names) {
            row.push(csv_table::number(field, name, line)?);
        }
        numbers.push((line, row));
    }
    Ok((names, numbers))
}

/// The points and their responses between the two frequencies [Hz].
type Responses = (Vec<String>, FrfData, (f64, f64));

fn responses(text: &str, from: f64, to: f64) -> Result<Responses, String> {
    let (names, rows) = table(text)?;
    let mut points = Vec::new();
    for pair in names[1..].chunks(2) {
        let point = pair[0].strip_suffix("_re").filter(|point| {
            !point.is_empty() && pair.len() == 2 && pair[1].strip_suffix("_im") == Some(*point)
        });
        let Some(point) = point else {
            return Err(format!(
                "the columns `{}` are no real and imaginary part of one point: `<point>_re,<point>_im`",
                pair.join(",")
            ));
        };
        points.push(point.to_owned());
    }
    if points.is_empty() {
        return Err("it has no column but the frequency".to_owned());
    }
    let mut omega: Vec<f64> = Vec::new();
    let mut channels = vec![Vec::new(); points.len()];
    // Preserve input endpoints. A round trip via radians can move a
    // reference frequency just outside its own measured band.
    let mut band = (0.0, 0.0);
    let mut before = -1.0;
    for (at, row) in &rows {
        let f = row[0];
        if f < 0.0 || f <= before {
            return Err(format!(
                "line {at}: the frequencies must rise from row to row, from 0 Hz on"
            ));
        }
        before = f;
        // The line at rest has no phase.
        if f > 0.0 && (from..=to).contains(&f) {
            if omega.is_empty() {
                band.0 = f;
            }
            band.1 = f;
            omega.push(TAU * f);
            for (channel, value) in channels.iter_mut().zip(row[1..].chunks_exact(2)) {
                channel.push(C64::new(value[0], value[1]));
            }
        }
    }
    if omega.len() < 12 {
        return Err(format!(
            "The band contains {} lines. At least 12 are needed",
            omega.len()
        ));
    }
    let channels = channels.into_iter().map(|h| (h, None)).collect();
    let data = FrfData::new_laplace(omega, channels).map_err(|why| why.to_string())?;
    Ok((points, data, band))
}

/// The expected modes, ascending. Their shapes are in the order of `points`, or empty when the table has none.
fn expected_modes(text: &str, points: &[String]) -> Result<Vec<Mode>, String> {
    let (names, rows) = table(text)?;
    let mut columns = Vec::new();
    // At a single point every mode has the same shape, so only the frequencies can tell them apart.
    if names.len() > 1 && points.len() > 1 {
        for point in points {
            let Some(column) = names[1..].iter().position(|name| name == point) else {
                return Err(format!(
                    "it has shapes, but no column for the point `{point}`"
                ));
            };
            columns.push(column + 1);
        }
    }
    let mut modes = Vec::with_capacity(rows.len());
    for (at, row) in &rows {
        if row[0] <= 0.0 {
            return Err(format!("line {at}: a mode needs a frequency above 0 Hz"));
        }
        let shape: Vec<C64> = columns.iter().map(|&k| C64::from_re(row[k])).collect();
        if !shape.is_empty() && shape.iter().all(|value| value.re == 0.0) {
            return Err(format!(
                "line {at}: a mode that is at rest at every point has no shape"
            ));
        }
        modes.push(Mode {
            frequency_hz: row[0],
            damping_ratio: 0.0,
            shape,
            frequency_ci_hz: f64::NAN,
            damping_ci: f64::NAN,
        });
    }
    modes.sort_by(|a, b| a.frequency_hz.total_cmp(&b.frequency_hz));
    Ok(modes)
}

struct Comparison {
    /// The expected modes in the band.
    expected: Vec<Mode>,
    /// How many more there are outside of it.
    outside: usize,
    found: ModeTableComparison,
}

struct Answer {
    points: Vec<String>,
    /// First and last line [Hz].
    band: (f64, f64),
    lines: usize,
    conjugated: bool,
    survey: Survey,
    comparison: Option<Comparison>,
}

fn answer(text: &str, expected: Option<&str>, from: f64, to: f64) -> Result<Answer, Refusal> {
    let bad = |why| (exit::INPUT, 0, why, LAYOUT);
    let (points, mut data, band) = responses(text, from, to).map_err(bad)?;
    let conjugated = data.mean_delay() < 0.0;
    if conjugated {
        for value in data.channels.iter_mut().flat_map(|channel| &mut channel.h) {
            *value = value.conj();
        }
    }
    let expected = expected
        .map(|text| expected_modes(text, &points))
        .transpose()
        .map_err(|why| (exit::INPUT, 1, why, EXPECTED_LAYOUT))?;
    let survey = survey(&data, &SurveyOptions::default()).map_err(|why| match why {
        ModalIdError::SnrTooLow { snr, floor } => (
            exit::REFUSED,
            0,
            format!(
                "the responses are {} times as strong as their noise, and modes are only looked for from {} on",
                figure(snr),
                figure(floor)
            ),
            "average more blows, or choose with --from and --to a band in which the part answers clearly",
        ),
        why => (
            exit::REFUSED,
            0,
            why.to_string(),
            "choose a narrower band with --from and --to",
        ),
    })?;
    let comparison = expected
        .map(|all| {
            let count = all.len();
            let expected: Vec<Mode> = all
                .into_iter()
                .filter(|mode| (band.0..=band.1).contains(&mode.frequency_hz))
                .collect();
            let found: Vec<Mode> = survey
                .modes
                .iter()
                .map(|found| found.mode.clone())
                .collect();
            let options = ModeCompareOptions {
                mac_floor: ALIKE,
                max_cents: NEAR_CENTS,
            };
            compare_mode_tables(&expected, &found, &options).map(|found| Comparison {
                outside: count - expected.len(),
                expected,
                found,
            })
        })
        .transpose()
        .map_err(|why| (exit::INPUT, 1, why.to_string(), EXPECTED_LAYOUT))?;
    Ok(Answer {
        points,
        band,
        lines: data.omega.len(),
        conjugated,
        survey,
        comparison,
    })
}

/// A frequency with five digits: its spread is often below the fourth.
fn hertz(value: f64) -> String {
    match format!("{value:.4e}").parse::<f64>() {
        Ok(short) => format!("{short} Hz"),
        Err(_) => format!("{value} Hz"),
    }
}

fn percent(value: f64) -> String {
    format!("{} %", figure(100.0 * value))
}

fn text(answer: &Answer) -> String {
    let Answer { survey, band, .. } = answer;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} mode{} between {} and {}, from {} point{} and {} lines",
        survey.modes.len(),
        if survey.modes.len() == 1 { "" } else { "s" },
        hertz(band.0),
        hertz(band.1),
        answer.points.len(),
        if answer.points.len() == 1 { "" } else { "s" },
        answer.lines,
    );
    if !survey.modes.is_empty() {
        out.push_str(
            "\n   frequency     damping   spread (half the difference between even and odd lines)\n",
        );
    }
    for found in &survey.modes {
        let mode = &found.mode;
        let _ = write!(
            out,
            "{:>12}  {:>10}   ",
            hertz(mode.frequency_hz),
            percent(mode.damping_ratio)
        );
        if mode.frequency_ci_hz.is_nan() {
            out.push_str("not found in both halves");
        } else {
            let _ = write!(
                out,
                "{} Hz, {}",
                figure(mode.frequency_ci_hz),
                percent(mode.damping_ci)
            );
        }
        if found.width_in_lines < 1.0 {
            out.push_str(
                ". Damping is uncertain because the peak is narrower than one frequency step",
            );
        }
        out.push('\n');
    }
    if !survey.doubtful.is_empty() {
        out.push_str("\nleft out, because without them the fit is almost as good:\n");
        for pole in &survey.doubtful {
            let _ = writeln!(
                out,
                "{:>12}  {:>10}",
                hertz(pole.frequency_hz),
                percent(pole.damping_ratio)
            );
        }
    }
    let _ = writeln!(
        out,
        "\nThese modes leave {} of the response unexplained.",
        percent(survey.misfit)
    );
    if answer.conjugated {
        out.push_str(
            "The phase rises through the resonances, so every imaginary part was read with the other sign.\n",
        );
    }
    if let Some(why) = cut_short(survey) {
        let _ = writeln!(
            out,
            "{why}, so modes may be missing. Select a narrower band with --from and --to."
        );
    }
    if let Some(Comparison {
        expected,
        outside,
        found,
    }) = &answer.comparison
    {
        out.push_str("\nbeside the expected modes:\n");
        for pair in &found.pairs {
            let _ = write!(
                out,
                "{:>12} expected, {} measured, {:+.1} %",
                hertz(pair.reference_hz),
                hertz(pair.candidate_hz),
                100.0 * (pair.candidate_hz / pair.reference_hz - 1.0)
            );
            if let Some(alike) = pair.mac {
                let _ = write!(out, ", shape MAC {alike:.2}");
            }
            out.push('\n');
        }
        for &k in &found.unmatched_reference {
            let _ = writeln!(
                out,
                "{:>12} expected, not measured",
                hertz(expected[k].frequency_hz)
            );
        }
        for &k in &found.unmatched_candidate {
            let _ = writeln!(
                out,
                "{:>12} measured, not expected",
                hertz(survey.modes[k].mode.frequency_hz)
            );
        }
        if *outside > 0 {
            let _ = writeln!(out, "{outside} more expected outside the band");
        }
    }
    let _ = writeln!(out, "\n{NO_CLAIM}.");
    out
}

fn cut_short(survey: &Survey) -> Option<String> {
    match &survey.end {
        ClimbEnd::Settled => None,
        ClimbEnd::HighestOrder => Some(format!(
            "The search ended at the highest order, {}",
            survey.orders.last().map_or(0, |order| order.order)
        )),
        ClimbEnd::FitFailed(why) => Some(format!("The search ended early ({why})")),
    }
}

fn quoted(text: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, text);
    out
}

/// A number, or `null` where there is none.
fn json(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else {
        "null".to_owned()
    }
}

fn joined(items: impl Iterator<Item = String>) -> String {
    items.collect::<Vec<_>>().join(",")
}

fn document(answer: &Answer) -> String {
    let survey = &answer.survey;
    let mut out = format!(
        "{{\"schema\":\"frankensim.modes-result.v1\",\"command\":\"modes\",\"status\":\"ok\",\"points\":[{}],\
         \"lines\":{},\"from_hz\":{:?},\"to_hz\":{:?},\"signal_to_noise\":{},\"conjugated\":{},\"order\":{},\
         \"cut_short\":{},\"unexplained\":{},\"qois\":[",
        joined(answer.points.iter().map(|point| quoted(point))),
        answer.lines,
        answer.band.0,
        answer.band.1,
        json(survey.snr),
        answer.conjugated,
        survey.orders.last().map_or(0, |order| order.order),
        cut_short(survey).map_or("null".to_owned(), |why| quoted(&why)),
        json(survey.misfit),
    );
    out += &joined(survey.modes.iter().enumerate().map(|(k, found)| {
        format!(
            "{{\"name\":\"mode-{0}-frequency\",\"value\":{1:?},\"unit\":\"Hz\"}},\
             {{\"name\":\"mode-{0}-damping\",\"value\":{2:?},\"unit\":\"1\"}}",
            k + 1,
            found.mode.frequency_hz,
            found.mode.damping_ratio
        )
    }));
    out += "],\"modes\":[";
    out += &joined(survey.modes.iter().map(|found| {
        let shape = answer.points.iter().zip(&found.mode.shape).map(|(point, value)| {
            format!("{{\"point\":{},\"re\":{:?},\"im\":{:?}}}", quoted(point), value.re, value.im)
        });
        format!(
            "{{\"frequency_hz\":{:?},\"damping_ratio\":{:?},\"frequency_spread_hz\":{},\"damping_spread\":{},\
             \"orders\":{},\"worth_widths\":{},\"worth_lines\":{},\"width_in_lines\":{},\"shape\":[{}]}}",
            found.mode.frequency_hz,
            found.mode.damping_ratio,
            json(found.mode.frequency_ci_hz),
            json(found.mode.damping_ci),
            found.stable_orders,
            json(found.worth.widths),
            json(found.worth.lines),
            json(found.width_in_lines),
            joined(shape)
        )
    }));
    out += "],\"doubtful\":[";
    out += &joined(survey.doubtful.iter().map(|pole| {
        format!(
            "{{\"frequency_hz\":{:?},\"damping_ratio\":{:?},\"worth_widths\":{},\"worth_lines\":{}}}",
            pole.frequency_hz,
            pole.damping_ratio,
            json(pole.worth.widths),
            json(pole.worth.lines)
        )
    }));
    out += "]";
    if let Some(Comparison {
        expected,
        outside,
        found,
    }) = &answer.comparison
    {
        let pairs = found.pairs.iter().map(|pair| {
            format!(
                "{{\"expected_hz\":{:?},\"measured_hz\":{:?},\"alike\":{}}}",
                pair.reference_hz,
                pair.candidate_hz,
                pair.mac.map_or("null".to_owned(), json)
            )
        });
        let missed = found
            .unmatched_reference
            .iter()
            .map(|&k| json(expected[k].frequency_hz));
        let extra = found
            .unmatched_candidate
            .iter()
            .map(|&k| json(survey.modes[k].mode.frequency_hz));
        let _ = write!(
            out,
            ",\"expected\":{{\"pairs\":[{}],\"not_measured_hz\":[{}],\"not_expected_hz\":[{}],\"outside_the_band\":{outside}}}",
            joined(pairs),
            joined(missed),
            joined(extra)
        );
    }
    let _ = writeln!(out, ",\"no_claim\":{}}}", quoted(NO_CLAIM));
    out
}

/// The files and the band [Hz].
fn parse(args: &[OsString]) -> Result<(Vec<&Path>, f64, f64), String> {
    let (mut files, mut from, mut to) = (Vec::new(), None, None);
    let mut rest = args.iter();
    while let Some(word) = rest.next() {
        let end = match word.to_str() {
            Some("--from") => &mut from,
            Some("--to") => &mut to,
            Some(option) if option.starts_with('-') => {
                return Err(format!("it does not know `{option}`"));
            }
            _ => {
                files.push(Path::new(word));
                continue;
            }
        };
        let value = rest
            .next()
            .and_then(|value| value.to_str()?.parse::<f64>().ok());
        let Some(value) = value.filter(|value| value.is_finite() && *value >= 0.0) else {
            return Err(format!(
                "`{}` needs a frequency in Hz",
                word.to_string_lossy()
            ));
        };
        if end.replace(value).is_some() {
            return Err(format!("`{}` stands there twice", word.to_string_lossy()));
        }
    }
    if files.is_empty() || files.len() > 2 {
        return Err("it takes one file of responses and at most one of expected modes".to_owned());
    }
    let (from, to) = (from.unwrap_or(0.0), to.unwrap_or(f64::INFINITY));
    if from >= to {
        return Err("`--from` must lie below `--to`".to_owned());
    }
    Ok((files, from, to))
}

pub(crate) fn run(
    args: &[OsString],
    mode: OutputMode,
    display: &mut Option<String>,
) -> CommandOutput {
    let refused = |class, what: String, fix: &str| {
        refusal(
            mode,
            class,
            &Diagnostic::new("modes", "cli-modes", what, fix),
            None,
        )
    };
    let (files, from, to) = match parse(args) {
        Ok(parsed) => parsed,
        Err(why) => return refused(exit::USAGE, why, USAGE),
    };
    let mut texts = Vec::with_capacity(2);
    for file in &files {
        match crate::kitchen_run::read_bounded_utf8(file) {
            Ok(text) => texts.push(text),
            Err(why) => return refused(exit::INPUT, why, USAGE),
        }
    }
    match answer(&texts[0], texts.get(1).map(String::as_str), from, to) {
        Ok(answer) => {
            *display = (mode == OutputMode::Text).then(|| text(&answer));
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: document(&answer),
                stderr: String::new(),
            }
        }
        Err((class, file, why, fix)) => {
            refused(class, format!("`{}`: {why}", files[file].display()), fix)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_read::JsonValue;

    /// Two modes at three points, of which `b` is at rest in the first one; `turn` is -1 for conjugated responses.
    fn plate(turn: f64) -> String {
        let mut text =
            "# made up\nfrequency_hz,a_re,a_im,b_re,b_im,c_re,c_im\n0,0,0,0,0,0,0\n".to_owned();
        for i in 0..200 {
            let f = 50.0 + 0.5 * f64::from(i);
            let part = |fk: f64, zeta: f64| C64::new(fk * fk - f * f, 2.0 * zeta * fk * f).recip();
            let (low, high) = (part(80.0, 0.01), part(120.0, 0.02));
            let _ = write!(text, "{f}");
            for (first, second) in [(1.0, 0.7), (0.0, -1.0), (-1.0, 0.7)] {
                let h = low.scale(1e4 * first) + high.scale(1e4 * second);
                let _ = write!(text, ",{:.9e},{:.9e}", h.re, turn * h.im);
            }
            text.push('\n');
        }
        text
    }

    fn numbers(document: &JsonValue, list: &str, name: &str) -> Vec<f64> {
        let rows = document.get(list).and_then(JsonValue::as_array).unwrap();
        rows.iter()
            .map(|row| row.f64_field(name).unwrap())
            .collect()
    }

    #[test]
    fn the_modes_come_out_whichever_way_the_phase_runs() {
        let mut both = Vec::new();
        for turn in [1.0, -1.0] {
            let answer = answer(&plate(turn), None, 0.0, f64::INFINITY).unwrap();
            assert_eq!(answer.conjugated, turn < 0.0);
            assert_eq!(answer.lines, 200);
            let result = JsonValue::parse(&document(&answer)).unwrap();
            let f = numbers(&result, "modes", "frequency_hz");
            let zeta = numbers(&result, "modes", "damping_ratio");
            assert_eq!(f.len(), 2, "{f:?}");
            assert!(
                (f[0] - 80.0).abs() < 1e-3 && (f[1] - 120.0).abs() < 1e-3,
                "{f:?}"
            );
            assert!(
                (zeta[0] - 0.01).abs() < 1e-5 && (zeta[1] - 0.02).abs() < 1e-5,
                "{zeta:?}"
            );
            let page = text(&answer);
            assert!(
                page.starts_with(
                    "2 modes between 50 Hz and 149.5 Hz, from 3 points and 200 lines\n"
                )
            );
            assert_eq!(
                page.contains("read with the other sign"),
                turn < 0.0,
                "{page}"
            );
            both.push(f);
        }
        assert_eq!(both[0], both[1]);
    }

    /// The plate of `examples/modes/`, beside a theory that was given its size, its material and the sensor's weight.
    #[test]
    fn a_measured_plate_has_the_modes_of_thin_plate_theory() {
        let file = |name: &str| {
            let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/modes");
            std::fs::read_to_string(folder.join(name)).unwrap()
        };
        let found = answer(
            &file("plate.csv"),
            Some(&file("plate-theory.csv")),
            300.0,
            400.0,
        )
        .unwrap();
        let comparison = found.comparison.as_ref().unwrap();
        assert_eq!(comparison.outside, 6);
        assert_eq!(comparison.found.pairs.len(), 4, "{}", text(&found));
        assert!(
            comparison.found.unmatched_candidate.is_empty(),
            "{}",
            text(&found)
        );
        for pair in &comparison.found.pairs {
            let off = pair.candidate_hz / pair.reference_hz - 1.0;
            assert!(off.abs() < 0.01, "{} Hz: {off}", pair.reference_hz);
            assert!(
                pair.mac.unwrap() > 0.9,
                "{} Hz: {:?}",
                pair.reference_hz,
                pair.mac
            );
        }
        assert!(!found.conjugated);
        assert!(cut_short(&found.survey).is_none());
    }

    #[test]
    fn expected_modes_are_found_by_their_shapes_or_by_frequency() {
        let shapes =
            "frequency_hz,c,b,a,unused\n118,1,-1.4,1,5\n81,1,0,-1,5\n140,1,0,1,5\n300,1,1,1,5\n";
        let found = answer(&plate(1.0), Some(shapes), 0.0, f64::INFINITY).unwrap();
        let page = text(&found);
        assert!(
            page.contains("81 Hz expected, 80 Hz measured, -1.2 %, shape MAC 1.00"),
            "{page}"
        );
        assert!(
            page.contains("118 Hz expected, 120 Hz measured, +1.7 %, shape MAC 1.00"),
            "{page}"
        );
        assert!(page.contains("140 Hz expected, not measured"), "{page}");
        assert!(page.contains("1 more expected outside the band"), "{page}");
        let result = JsonValue::parse(&document(&found)).unwrap();
        let expected = result.get("expected").unwrap();
        assert_eq!(numbers(expected, "pairs", "expected_hz"), [81.0, 118.0]);

        let found = answer(
            &plate(1.0),
            Some("frequency_hz\n60\n121\n"),
            0.0,
            f64::INFINITY,
        )
        .unwrap();
        let page = text(&found);
        assert!(
            page.contains("121 Hz expected, 120 Hz measured, -0.8 %\n"),
            "{page}"
        );
        assert!(page.contains("60 Hz expected, not measured"), "{page}");
        assert!(page.contains("80 Hz measured, not expected"), "{page}");

        let mut one = String::new();
        for line in plate(1.0).lines() {
            let columns: Vec<&str> = line.split(',').take(3).collect();
            one += &(columns.join(",") + "\n");
        }
        let expected = "frequency_hz,a\n60,1\n81,1\n118,1\n";
        let page = text(&answer(&one, Some(expected), 0.0, f64::INFINITY).unwrap());
        assert!(
            page.contains("81 Hz expected, 80 Hz measured, -1.2 %\n"),
            "{page}"
        );
        assert!(
            page.contains("118 Hz expected, 120 Hz measured, +1.7 %\n"),
            "{page}"
        );
        assert!(page.contains("60 Hz expected, not measured"), "{page}");
    }

    #[test]
    fn reference_on_the_first_measured_line_is_in_band() {
        let expected = "frequency_hz\n51.9\n52\n118\n";
        let found = answer(&plate(1.0), Some(expected), 52.0, 150.0).unwrap();
        assert_eq!(found.band.0, 52.0);
        let comparison = found.comparison.unwrap();
        assert_eq!(comparison.outside, 1);
        assert_eq!(comparison.expected[0].frequency_hz, 52.0);
    }

    #[test]
    fn a_file_that_says_something_else_is_refused() {
        let good = plate(1.0);
        for (from, to, wanted) in [
            ("frequency_hz,", "omega,", "begin with `frequency_hz`"),
            (
                "a_re,a_im",
                "a_abs,a_phase",
                "`a_abs,a_phase` are no real and imaginary part",
            ),
            (
                "a_re,a_im",
                "a_re,x_im",
                "`a_re,x_im` are no real and imaginary part",
            ),
            ("c_re,c_im", "a_re,a_im", "two columns are called `a_re`"),
            (",c_im", "", "7 columns, but the first row names 6"),
            ("\n50,", "\n50,1,", "8 columns, but the first row names 7"),
            ("\n50.5,", "\n49,", "must rise from row to row"),
            (
                "\n50.5,",
                "\nfifty,",
                "`fifty` under `frequency_hz` is no number",
            ),
            (
                "\n50.5,",
                "\nNaN,",
                "`NaN` under `frequency_hz` is no number",
            ),
        ] {
            assert_eq!(good.matches(from).count(), 1, "{from}");
            let told = answer(&good.replacen(from, to, 1), None, 0.0, f64::INFINITY);
            let (class, file, why, _) = told.err().unwrap();
            assert_eq!((class, file), (exit::INPUT, 0));
            assert!(why.contains(wanted), "{wanted}: {why}");
        }
        for (expected, wanted) in [
            ("frequency_hz,a,b\n80,1,0\n", "no column for the point `c`"),
            ("frequency_hz,a,b,c\n80,0,0,0\n", "at rest at every point"),
            ("frequency_hz\n0\n", "above 0 Hz"),
        ] {
            let told = answer(&good, Some(expected), 0.0, f64::INFINITY);
            let (class, file, why, _) = told.err().unwrap();
            assert_eq!((class, file), (exit::INPUT, 1), "the second file is meant");
            assert!(why.contains(wanted), "{wanted}: {why}");
        }
        let (_, _, why, _) = answer(&good, None, 50.0, 55.0).err().unwrap();
        assert!(why.contains("11 lines lie in the band"), "{why}");
    }

    #[test]
    fn the_band_and_the_files_are_read_from_the_command() {
        let read = |line: &str| {
            let words: Vec<OsString> = line.split(' ').map(OsString::from).collect();
            parse(&words).map(|(files, from, to)| (files.len(), from, to))
        };
        assert_eq!(read("a.csv"), Ok((1, 0.0, f64::INFINITY)));
        assert_eq!(read("--to 90 a.csv --from 1e1 b.csv"), Ok((2, 10.0, 90.0)));
        for bad in [
            "--from 10",
            "a.csv b.csv c.csv",
            "a.csv --from",
            "a.csv --from ten",
            "a.csv --from -1",
            "a.csv --to 5 --to 6",
            "a.csv --from 9 --to 9",
            "a.csv --band 9",
        ] {
            assert!(read(bad).is_err(), "{bad}");
        }
    }
}
