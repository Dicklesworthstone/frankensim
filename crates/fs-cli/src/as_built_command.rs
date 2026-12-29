//! Whether a finished part can lie inside its tolerance, as [`fs_asbuilt::minimax`] answers it.
//!
//! Each row pairs a design position and a measured position in the axes of the drawing and the machine.
//! Coordinates carry units in the header (`x_mm` or `measured_x_inch`) or share a declared `--unit`.
//! The part is turned and shifted as a whole until its worst point is off by as
//! little as possible. A least-squares fit answers another question and can refuse a part that fits.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_asbuilt::minimax::{Minimax3Registration, register3_minimax};
use fs_asbuilt::rigid3::{Fiducial3, Point3, Rigid3Error, register3, register3_similarity};
use fs_exec::Cx;

use crate::cli_output::figure;
use crate::csv_table;
use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) const USAGE: &str = "frankensim as-built <points.csv> [--unit <um|mm|cm|m|inch>] [--tolerance <length>] [--uncertainty <length>] [--ledger <ledger.db>]";
const NO_CLAIM: &str = "This check covers only the listed points, all with the same tolerance. It fixes no drawing datum";
const LAYOUT: &str = "write one row per point under a first row like \
                      `point,x_mm,y_mm,z_mm,measured_x_mm,measured_y_mm,measured_z_mm`, as in examples/as-built/ball-plate.csv. \
                      A flat pattern may omit both z columns";
/// `(name, metres)`.
pub(crate) type Unit = (&'static str, f64);
pub(crate) const LENGTHS: &[Unit] = &[
    ("um", 1e-6),
    ("mm", 1e-3),
    ("cm", 1e-2),
    ("m", 1.0),
    ("inch", 0.0254),
];
/// The two limits of the smallest largest deviation come this close to each other.
const GAP: f64 = 1e-3;
/// Rows that a table on the screen may have; the JSON answer has every point.
const MOST_ROWS: usize = 24;

struct Points {
    names: Vec<String>,
    fiducials: Vec<Fiducial3>,
    /// The unit of the design, in which everything is worked out and said.
    unit: Unit,
    /// No z was given.
    flat: bool,
}

/// `0.05mm` or `2 um` in metres.
pub(crate) fn length(text: &str, declared: Option<Unit>) -> Option<f64> {
    let end = text
        .find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c)))
        .unwrap_or(text.len());
    let (_, metres) = match text[end..].trim() {
        "" => declared?,
        suffix => LENGTHS.iter().copied().find(|u| u.0 == suffix)?,
    };
    let value: f64 = text[..end].parse().ok()?;
    let length = value * metres;
    let explicit_zero = text[..end]
        .split(['e', 'E'])
        .next()?
        .chars()
        .all(|c| matches!(c, '0' | '.' | '+' | '-'));
    (length.is_finite() && (length > 0.0 || (length == 0.0 && explicit_zero))).then_some(length)
}

fn points(text: &str, declared: Option<Unit>) -> Result<Points, String> {
    let (names, rows) = csv_table::rows(text)?;
    if rows.len() > fs_asbuilt::MAX_AS_BUILT_POINTS {
        return Err(format!(
            "the table has more than {} points",
            fs_asbuilt::MAX_AS_BUILT_POINTS
        ));
    }
    let point = names.iter().position(|name| name == "point");
    let point = point.ok_or("it has no column `point` with a name for every point")?;
    // Column and unit of x, y and z of the design and of the measurement.
    let mut columns: [[Option<(usize, Unit)>; 3]; 2] = [[None; 3]; 2];
    for (k, name) in names.iter().enumerate() {
        if k == point {
            continue;
        }
        let measured = name.strip_prefix("measured_");
        let coord = measured.unwrap_or(name);
        let (letter, suffix) = coord
            .split_once('_')
            .map_or((coord, None), |(a, u)| (a, Some(u)));
        let axis = ["x", "y", "z"].iter().position(|&known| known == letter);
        let unit = match suffix {
            Some(s) => LENGTHS.iter().copied().find(|u| u.0 == s),
            None if axis.is_some() && declared.is_none() => {
                return Err(format!(
                    "give `{name}` a unit in the header or use `--unit` for all coordinates"
                ));
            }
            None => declared,
        };
        let place = axis.zip(unit);
        let Some((axis, unit)) = place else {
            return Err(format!(
                "the column `{name}` is neither `point` nor a coordinate such as `x_mm` or `measured_x_inch`"
            ));
        };
        let set = &mut columns[usize::from(measured.is_some())];
        if let Some((given, _)) = declared.filter(|u| *u != unit) {
            return Err(format!(
                "the column `{name}` disagrees with `--unit {given}`"
            ));
        }
        if set[axis].is_some() {
            return Err(format!("the column `{name}` repeats a coordinate"));
        }
        if set.iter().flatten().any(|(_, other)| *other != unit) {
            return Err(format!(
                "the column `{name}` is in another unit than its neighbours"
            ));
        }
        set[axis] = Some((k, unit));
    }
    let flat = columns.iter().all(|set| set[2].is_none());
    let mut places = [[0usize; 3]; 2];
    for (set, (columns, prefix)) in places.iter_mut().zip(columns.iter().zip(["", "measured_"])) {
        for (axis, letter) in ["x", "y", "z"].into_iter().enumerate() {
            match columns[axis] {
                Some((k, _)) => set[axis] = k,
                None if flat && axis == 2 => {}
                None => return Err(format!("it has no column `{prefix}{letter}_…`")),
            }
        }
    }
    let unit = columns[0][0].map_or(LENGTHS[1], |(_, unit)| unit);
    let measured_unit = columns[1][0].map_or(LENGTHS[1], |(_, unit)| unit);
    // Equal units must not cost a rounding.
    let scale = [
        1.0,
        if measured_unit == unit {
            1.0
        } else {
            measured_unit.1 / unit.1
        },
    ];

    let mut read = Points {
        names: Vec::with_capacity(rows.len()),
        fiducials: Vec::with_capacity(rows.len()),
        unit,
        flat,
    };
    let mut seen = std::collections::BTreeSet::new();
    for (line, fields) in rows {
        if fields[point].is_empty() || !seen.insert(fields[point]) {
            return Err(format!(
                "line {line}: a point needs a name of its own, not `{}`",
                fields[point]
            ));
        }
        let mut pair = [[0.0; 3]; 2];
        for (which, set) in places.iter().enumerate() {
            // Without z every point lies at height 0.
            for (axis, &k) in set.iter().enumerate().take(if flat { 2 } else { 3 }) {
                let value = csv_table::number(fields[k], &names[k], line)?;
                let scaled = scale[which] * value;
                if !scaled.is_finite() || (value != 0.0 && scaled == 0.0) {
                    return Err(format!(
                        "line {line}: `{}` is out of range in {}",
                        names[k], unit.0
                    ));
                }
                pair[which][axis] = scaled;
            }
        }
        let made =
            |[x, y, z]: [f64; 3]| Point3::new(x, y, z).map_err(|why| format!("line {line}: {why}"));
        read.fiducials
            .push(Fiducial3::new(made(pair[0])?, made(pair[1])?));
        read.names.push(fields[point].to_owned());
    }
    Ok(read)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Verdict {
    Fits,
    DoesNotFit,
    Open,
}

struct Answer {
    points: Points,
    found: Minimax3Registration,
    /// Allowed distance of a point from its place, in the design's unit.
    tolerance: Option<f64>,
    /// A measured point may itself be off by this much.
    uncertainty: f64,
    hint: Option<String>,
}

impl Answer {
    /// If every measured point is off by `u` at most, the largest deviation of any alignment changes by `u` at most.
    fn verdict(&self) -> Option<Verdict> {
        let tolerance = self.tolerance?;
        let allowed = fs_ivl::Interval::point(tolerance);
        let error = fs_ivl::Interval::point(self.uncertainty);
        Some(if self.found.at_most() <= (allowed - error).lo() {
            Verdict::Fits
        } else if self.found.at_least() > (allowed + error).hi() {
            Verdict::DoesNotFit
        } else {
            Verdict::Open
        })
    }
}

fn answer(
    points: Points,
    tolerance: Option<f64>,
    uncertainty: f64,
    cx: &Cx<'_>,
) -> Result<Answer, Rigid3Error> {
    // Both in the design's unit.
    let (tolerance, uncertainty) = (
        tolerance.map(|metres| metres / points.unit.1),
        uncertainty / points.unit.1,
    );
    if !uncertainty.is_finite()
        || tolerance
            .is_some_and(|t| t <= 0.0 || !(t + uncertainty).is_finite() || !(2.0 * t).is_finite())
    {
        return Err(Rigid3Error::InvalidScalar {
            field: "tolerance and uncertainty",
            requirement: "lengths representable in the design unit",
        });
    }
    let decide: Vec<f64> = tolerance
        .iter()
        .flat_map(|allowed| [allowed - uncertainty, allowed + uncertainty])
        .collect();
    let found = register3_minimax(&points.fiducials, GAP, &decide, cx)?;
    let hint = hint(&points, &found, cx)?;
    Ok(Answer {
        points,
        found,
        tolerance,
        uncertainty,
        hint,
    })
}

/// What a wrong file looks like: a unit that is not the column's, or a mirror image.
fn hint(
    points: &Points,
    found: &Minimax3Registration,
    cx: &Cx<'_>,
) -> Result<Option<String>, Rigid3Error> {
    let similar = register3_similarity(&points.fiducials, 0.05, cx)?;
    if let Some(unit) = similar.scale().suspicion()
        && unit.log_gap() < 0.02
    {
        return Ok(Some(format!(
            "The measured points lie {} times as far apart as the design's, which is close to {}. Is a column's unit wrong?",
            figure(similar.scale().estimate()),
            unit.conversion_name()
        )));
    }
    if points.flat {
        let over = found.registration().rotation()[2][2] < 0.0;
        return Ok(over.then(|| {
            "The measured pattern matches the design's mirror image. Check whether the part was measured from the other side."
                .to_owned()
        }));
    }
    let mut mirrored = Vec::with_capacity(points.fiducials.len());
    for (index, fiducial) in points.fiducials.iter().enumerate() {
        if index.is_multiple_of(256) {
            cx.checkpoint().map_err(|_| Rigid3Error::Cancelled {
                phase: "as-built.mirror",
            })?;
        }
        let p = fiducial.design();
        mirrored.push(Fiducial3::new(
            Point3::new(p.x(), p.y(), -p.z())?,
            fiducial.measured(),
        ));
    }
    let plain = register3(&points.fiducials, cx)?.residual_rms();
    // A mirror image that has no unique fit explains nothing.
    let better = match register3(&mirrored, cx) {
        Ok(fit) => fit.residual_rms() < 0.1 * plain,
        Err(cancelled @ Rigid3Error::Cancelled { .. }) => return Err(cancelled),
        Err(_) => false,
    };
    Ok(better.then(|| {
        "The measured points are much closer to the design's mirror image. Check whether one axis has the wrong sign or two are exchanged."
            .to_owned()
    }))
}

/// `value` with `decimals` places, rounded away from the side on which a limit holds.
fn limit(value: f64, decimals: usize, up: bool) -> String {
    let scale = 10f64.powi(i32::try_from(decimals).unwrap_or(0));
    let whole = value * scale;
    if !whole.is_finite() || (value > 0.0 && whole < 1.0) {
        return format!("{value:e}");
    }
    let whole = if up { whole.ceil() } else { whole.floor() };
    format!("{:.decimals$}", whole / scale)
}

fn size([x, y, z]: [f64; 3]) -> f64 {
    z.mul_add(z, x.mul_add(x, y * y)).sqrt()
}

fn text(answer: &Answer) -> String {
    let found = &answer.found;
    let unit = answer.points.unit.0;
    // Three figures for the largest deviation, one more for the limits.
    let decimals = if found.at_most() > 0.0 {
        (2.0 - found.at_most().log10().floor()).clamp(0.0, 12.0) as usize
    } else {
        3
    };
    let most = limit(found.at_most(), decimals + 1, true);
    let least = limit(found.at_least(), decimals + 1, false);
    let plain = limit(found.least_squares_largest(), decimals + 1, true);
    let mut out = match answer.verdict() {
        None => {
            format!("One alignment keeps every listed point within {most} {unit} of its target.\n")
        }
        Some(Verdict::Fits) => format!(
            "The part fits. One alignment keeps every listed point within {most} {unit} of its target.\n"
        ),
        Some(Verdict::DoesNotFit) => format!(
            "The part does not fit. Every alignment leaves at least one point off by {least} {unit} or more.\n"
        ),
        Some(Verdict::Open) => format!(
            "Not decided. The smallest achievable maximum deviation lies between {least} and {most} {unit}.\n"
        ),
    };
    if let Some(allowed) = answer.tolerance {
        let _ = writeln!(
            out,
            "Each point may deviate by {} {unit} (zone diameter {} {unit}).",
            figure(allowed),
            figure(2.0 * allowed)
        );
    }
    if answer.uncertainty > 0.0 {
        let _ = writeln!(
            out,
            "Each measured position may be off by up to {} {unit}.",
            figure(answer.uncertainty)
        );
    }
    if let Some(hint) = &answer.hint {
        let _ = writeln!(out, "{hint}");
    }
    let _ = write!(
        out,
        "\nNo alignment gets below {least} {unit}. A least-squares fit leaves up to {plain} {unit}"
    );
    let refused = answer.verdict() == Some(Verdict::Fits)
        && answer
            .tolerance
            .is_some_and(|allowed| found.least_squares_largest() + answer.uncertainty > allowed);
    out.push_str(if refused {
        ". Relying on that alignment alone would have rejected this part.\n"
    } else {
        ".\n"
    });
    let registration = found.registration();
    let _ = writeln!(
        out,
        "The design is turned by {} degrees. Its origin lies at {} {unit} in the measured axes.",
        figure(registration.rotation_angle_rad().to_degrees()),
        registration
            .translation()
            .map(|value| format!("{value:.decimals$}"))
            .join(", ")
    );

    let mut order: Vec<usize> = (0..answer.points.names.len()).collect();
    let all = order.len();
    if all > MOST_ROWS {
        order.sort_by(|&a, &b| size(found.deviations()[b]).total_cmp(&size(found.deviations()[a])));
        order.truncate(MOST_ROWS);
        let _ = write!(out, "\nThe {MOST_ROWS} worst of {all} points");
    } else {
        out.push_str("\nEvery point");
    }
    let _ = writeln!(out, " in {unit} along the design's axes");
    let wide = order
        .iter()
        .map(|&k| answer.points.names[k].chars().count());
    let wide = wide.max().unwrap_or(0).max(5);
    let _ = writeln!(
        out,
        "{:wide$}  {:>12}  {:>12}  {:>12}  {:>12}",
        "point", "off by", "x", "y", "z"
    );
    for k in order {
        let off = found.deviations()[k];
        let _ = write!(out, "{:wide$}", answer.points.names[k]);
        for value in [size(off), off[0], off[1], off[2]] {
            let _ = write!(out, "  {value:>12.decimals$}");
        }
        out.push('\n');
    }
    let _ = write!(out, "\n{NO_CLAIM}");
    if answer.uncertainty == 0.0 {
        out.push_str(". Measurements are treated as exact unless you specify --uncertainty");
    }
    out.push_str(".\n");
    out
}

fn quoted(text: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, text);
    out
}

fn document(answer: &Answer) -> String {
    let found = &answer.found;
    let unit = answer.points.unit.0;
    let or_null = |value: Option<String>| value.unwrap_or_else(|| "null".to_owned());
    let rows = answer.points.names.iter().zip(found.deviations());
    let rows: Vec<String> = rows
        .map(|(name, off)| {
            format!(
                "{{\"point\":{},\"off_by\":{:?},\"x\":{:?},\"y\":{:?},\"z\":{:?}}}",
                quoted(name),
                size(*off),
                off[0],
                off[1],
                off[2]
            )
        })
        .collect();
    let verdict = answer.verdict().map(|verdict| {
        quoted(match verdict {
            Verdict::Fits => "fits",
            Verdict::DoesNotFit => "does-not-fit",
            Verdict::Open => "not-decided",
        })
    });
    format!(
        "{{\"schema\":\"frankensim.as-built-result.v1\",\"command\":\"as-built\",\"status\":\"ok\",\"verdict\":{},\
         \"unit\":{},\"tolerance\":{},\"uncertainty\":{:?},\
         \"qois\":[{{\"name\":\"largest-deviation\",\"value\":{:?},\"unit\":{1}}}],\
         \"no_alignment_below\":{:?},\"least_squares_largest\":{:?},\"steps\":{},\"hint\":{},\
         \"rotation\":{:?},\"translation\":{:?},\"points\":[{}],\"no_claim\":{}}}\n",
        or_null(verdict),
        quoted(unit),
        or_null(answer.tolerance.map(|allowed| format!("{allowed:?}"))),
        answer.uncertainty,
        found.at_most(),
        found.at_least(),
        found.least_squares_largest(),
        found.steps(),
        or_null(answer.hint.as_deref().map(quoted)),
        found.registration().rotation(),
        found.registration().translation(),
        rows.join(","),
        quoted(NO_CLAIM)
    )
}

struct Request<'a> {
    file: &'a Path,
    unit: Option<Unit>,
    tolerance: Option<f64>,
    uncertainty: f64,
}

fn parse(args: &[OsString]) -> Result<Request<'_>, String> {
    let (mut file, mut tolerance, mut uncertainty) = (None, None, None);
    let mut unit = None;
    let mut rest = args.iter();
    while let Some(word) = rest.next() {
        let end = match word.to_str() {
            Some("--unit") => &mut unit,
            Some("--tolerance") => &mut tolerance,
            Some("--uncertainty") => &mut uncertainty,
            Some(option) if option.starts_with('-') => {
                return Err(format!("it does not know `{option}`"));
            }
            _ => {
                if file.replace(Path::new(word)).is_some() {
                    return Err("it takes one file of points".to_owned());
                }
                continue;
            }
        };
        let value = rest
            .next()
            .and_then(|v| v.to_str())
            .ok_or_else(|| format!("`{}` needs a value", word.to_string_lossy()))?;
        if end.replace(value).is_some() {
            return Err(format!("`{}` stands there twice", word.to_string_lossy()));
        }
    }
    let file = file.ok_or("it needs a file of points")?;
    let unit = unit
        .map(|s| {
            LENGTHS
                .iter()
                .copied()
                .find(|u| u.0 == s)
                .ok_or("`--unit` takes um, mm, cm, m or inch")
        })
        .transpose()?;
    // Resolve lengths after collecting the options so their order does not matter.
    let limit = |s: &str, flag: &str, zero| {
        length(s, unit).filter(|v| zero || *v > 0.0)
            .ok_or_else(|| format!("`{flag}` needs a length, such as `0.05mm` or `2um`. For a bare number, give `--unit`"))
    };
    Ok(Request {
        file,
        unit,
        tolerance: tolerance
            .map(|s| limit(s, "--tolerance", false))
            .transpose()?,
        uncertainty: uncertainty
            .map(|s| limit(s, "--uncertainty", true))
            .transpose()?
            .unwrap_or(0.0),
    })
}

pub(crate) fn run(
    args: &[OsString],
    mode: OutputMode,
    display: &mut Option<String>,
) -> CommandOutput {
    let refused = |class, what: String, fix: &str| {
        let told = Diagnostic::new("as-built", "cli-as-built", what, fix);
        refusal(mode, class, &told, None)
    };
    let Request {
        file,
        unit,
        tolerance,
        uncertainty,
    } = match parse(args) {
        Ok(parsed) => parsed,
        Err(why) => return refused(exit::USAGE, why, USAGE),
    };
    let named = |why: String| format!("`{}`: {why}", file.display());
    let read = match crate::kitchen_run::read_bounded_utf8(file) {
        Ok(text) => points(&text, unit),
        Err(why) => return refused(exit::INPUT, why, USAGE),
    };
    let read = match read {
        Ok(read) => read,
        Err(why) => return refused(exit::INPUT, named(why), LAYOUT),
    };
    let found = crate::kitchen_appliance::with_cx(0, |cx| answer(read, tolerance, uncertainty, cx));
    match found {
        Ok(answer) => {
            *display = (mode == OutputMode::Text).then(|| text(&answer));
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: document(&answer),
                stderr: String::new(),
            }
        }
        Err(why) => refused(
            exit::REFUSED,
            named(why.to_string()),
            "give at least three points that do not lie on one line, in the design and as measured. If the fit prefers a \
             mirror image, an axis has the wrong sign or two are exchanged",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_read::JsonValue;

    fn asked(text: &str, tolerance: Option<&str>, uncertainty: &str) -> Answer {
        let read = points(text, None).unwrap();
        let tolerance = tolerance.map(|text| length(text, None).unwrap());
        let uncertainty = length(uncertainty, None).unwrap();
        crate::kitchen_appliance::with_cx(0, |cx| answer(read, tolerance, uncertainty, cx)).unwrap()
    }

    /// The corners of a plate of 80 x 50 x 10 mm, one of them `out` mm too high, seen by a machine that lies turned by a
    /// quarter about z. `row` writes the measured x, y and z.
    fn plate(first: &str, out: f64, row: impl Fn([f64; 3]) -> [f64; 3]) -> String {
        let mut text = format!("{first}\n");
        for k in 0..8 {
            let side = |bit: usize, length: f64| if k & bit == 0 { 0.0 } else { length };
            let (x, y, z) = (side(1, 80.0), side(2, 50.0), side(4, 10.0));
            let high = if k == 7 { z + out } else { z };
            let [a, b, c] = row([200.0 - y, 30.0 + x, high - 5.0]);
            let _ = writeln!(text, "p{k},{x},{y},{z},{a},{b},{c}");
        }
        text
    }
    const MM: &str = "point,x_mm,y_mm,z_mm,measured_x_mm,measured_y_mm,measured_z_mm";

    /// Two measurements of one ball plate, of which the first stands for the design (examples/as-built/README.md).
    #[test]
    fn a_measured_ball_plate_fits_where_least_squares_would_refuse_it() {
        let file =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/as-built/ball-plate.csv");
        let plate = std::fs::read_to_string(&file).unwrap();
        let fits = asked(&plate, Some("1um"), "0um");
        assert_eq!(fits.verdict(), Some(Verdict::Fits));
        let (least, most) = (fits.found.at_least(), fits.found.at_most());
        assert!(0.000_849 < least && most < 0.000_851, "{least} {most}");
        assert!(fits.found.least_squares_largest() > 0.001_18);
        assert!(fits.hint.is_none(), "{:?}", fits.hint);
        let page = text(&fits);
        assert!(
            page.starts_with(
                "The part fits. One alignment keeps every listed point within 0.00085"
            ),
            "{page}"
        );
        assert!(page.contains("Each point may deviate by 0.001 mm (zone diameter 0.002 mm)."));
        assert!(page.contains("would have rejected this part"), "{page}");
        assert!(page.contains("turned by 30 degrees"), "{page}");

        let not = asked(&plate, Some("0.8um"), "0um");
        assert_eq!(not.verdict(), Some(Verdict::DoesNotFit));
        for (limit, uncertainty, verdict) in [
            ("1um", "0um", "SATISFIED"),
            ("0.8um", "0um", "VIOLATED"),
            ("0.9um", "0.1um", "INDETERMINATE"),
        ] {
            let out = crate::run(
                [
                    "as-built",
                    file.to_str().unwrap(),
                    "--tolerance",
                    limit,
                    "--uncertainty",
                    uncertainty,
                    "--explain-level",
                    "0",
                ]
                .map(String::from),
            );
            assert_eq!(out.exit_code, exit::SUCCESS, "{}", out.stderr);
            assert!(
                out.stdout.contains(&format!("[L0 {verdict}]")),
                "{}",
                out.stdout
            );
        }
        // What the measurement leaves open is not decided by the program.
        let open = asked(&plate, Some("0.9um"), "0.1um");
        assert_eq!(open.verdict(), Some(Verdict::Open));
        assert!(text(&open).starts_with(
            "Not decided. The smallest achievable maximum deviation lies between 0.00084"
        ));
        let fits = asked(&plate, Some("1um"), "0.1um");
        assert_eq!(fits.verdict(), Some(Verdict::Fits));

        let result = JsonValue::parse(&document(&open)).unwrap();
        assert_eq!(result.str_field("verdict"), Some("not-decided"));
        assert_eq!(
            result.f64_field("no_alignment_below"),
            Some(open.found.at_least())
        );
        let rows = result.get("points").and_then(JsonValue::as_array).unwrap();
        assert_eq!(rows.len(), 12);
        let off = |row: &JsonValue| row.f64_field("off_by").unwrap();
        let worst = rows.iter().map(off).fold(0.0, f64::max);
        assert!((worst - open.found.at_most()).abs() < 1e-8);
    }

    #[test]
    fn the_unit_of_the_machine_does_not_change_the_answer() {
        let mm = asked(&plate(MM, 0.1, |p| p), Some("0.06mm"), "0mm");
        let inch = plate(
            "point,x_mm,y_mm,z_mm,measured_x_inch,measured_y_inch,measured_z_inch",
            0.1,
            |p| p.map(|value| value / 25.4),
        );
        let inch = asked(&inch, Some("0.006cm"), "0um");
        assert_eq!(mm.verdict(), Some(Verdict::Fits), "{}", text(&mm));
        assert_eq!(inch.verdict(), Some(Verdict::Fits));
        assert!((mm.found.at_most() - inch.found.at_most()).abs() < 1e-9);
        assert!(mm.hint.is_none() && inch.hint.is_none());
        // The corner is 0.1 mm too far from the one below it, and half of that cannot be avoided.
        let (least, most) = (mm.found.at_least(), mm.found.at_most());
        assert!(0.0499 < least && least <= 0.05 && 0.05 <= most && most < 0.0501);
        assert!(text(&mm).contains("would have rejected this part"));
    }

    #[test]
    fn a_wrong_unit_and_a_mirror_image_are_named() {
        let told = |text: &str| asked(text, None, "0mm").hint.unwrap();
        let unit = told(&plate(MM, 0.0, |p| p.map(|value| value / 25.4)));
        assert!(unit.contains("1/25.4 (millimetre to inch)"), "{unit}");
        let swapped = told(&plate(MM, 0.02, |[a, b, c]| [b, a, c]));
        assert!(swapped.contains("two are exchanged"), "{swapped}");
        let flat = "point,x_mm,y_mm,measured_x_mm,measured_y_mm\na,0,0,0,0\nb,30,0,-30,0\nc,0,20,0,20\nd,30,9,-30,9\n";
        let turned = told(flat);
        assert!(
            turned
                .contains("mirror image. Check whether the part was measured from the other side"),
            "{turned}"
        );
        let flat = asked(&flat.replace("-30", "30"), None, "0mm");
        assert!(flat.hint.is_none());
        assert!(flat.found.at_most() < 1e-10);
        assert!(text(&flat).starts_with("One alignment keeps every listed point within "));
    }

    #[test]
    fn lengths_must_remain_finite_in_the_design_unit() {
        let small = plate(&MM.replace("_mm", "_um"), 0.02, |p| p);
        let result = crate::kitchen_appliance::with_cx(0, |cx| {
            answer(
                points(&small, None).unwrap(),
                length("1e306m", None),
                0.0,
                cx,
            )
        });
        assert!(matches!(result, Err(Rigid3Error::InvalidScalar { .. })));
    }

    #[test]
    fn a_declared_unit_covers_unlabelled_axes_and_distances() {
        let words = [
            "holes.csv",
            "--tolerance",
            "0.05",
            "--unit",
            "mm",
            "--uncertainty",
            "2um",
        ]
        .map(OsString::from);
        let q = parse(&words).unwrap();
        let labelled = plate(MM, 0.02, |p| p);
        let bare = labelled.replace("_mm", "");
        let read = points(&bare, q.unit).unwrap();
        let fit =
            crate::kitchen_appliance::with_cx(0, |cx| answer(read, q.tolerance, q.uncertainty, cx))
                .unwrap();
        assert_eq!(
            document(&fit),
            document(&asked(&labelled, Some("0.05mm"), "2um"))
        );
        assert!(points(&labelled, q.unit).is_ok());
        assert!(points(&bare, None).err().unwrap().contains("--unit"));
        assert!(
            points(&labelled.replace("measured_x_mm", "measured_x_cm"), q.unit)
                .err()
                .unwrap()
                .contains("disagrees")
        );
        assert!(
            points(&bare.replacen(",y,", ",x_mm,", 1), q.unit)
                .err()
                .unwrap()
                .contains("repeats")
        );
    }

    #[test]
    fn a_file_that_says_something_else_is_refused() {
        let good = plate(MM, 0.0, |p| p);
        for (from, to, wanted) in [
            ("point,", "name,", "no column `point`"),
            (
                "x_mm,y_mm,z_mm,m",
                "x_mm,y_mm,z_km,m",
                "the column `z_km` is neither",
            ),
            (
                "x_mm,y_mm,z_mm,m",
                "x_mm,y_mm,z_cm,m",
                "`z_cm` is in another unit",
            ),
            (
                ",measured_z_mm",
                ",measured_w_mm",
                "the column `measured_w_mm` is neither",
            ),
            (
                "\np3,",
                "\np2,",
                "line 5: a point needs a name of its own, not `p2`",
            ),
            (
                "\np3,80,",
                "\np3,wide,",
                "line 5: `wide` under `x_mm` is no number",
            ),
            (
                "\np3,80,",
                "\np3,80,80,",
                "line 5: 8 columns, but the first row names 7",
            ),
        ] {
            assert_eq!(good.matches(from).count(), 1, "{from}");
            let why = points(&good.replacen(from, to, 1), None).err().unwrap();
            assert!(why.contains(wanted), "{wanted}: {why}");
        }
        let half = "point,x_mm,y_mm,measured_x_mm,measured_y_mm,measured_z_mm\na,0,0,0,0,0\n";
        assert!(
            points(half, None)
                .err()
                .unwrap()
                .contains("no column `z_…`")
        );

        let read = |line: &str| {
            let words: Vec<OsString> = line.split(' ').map(OsString::from).collect();
            parse(&words).map(|r| (r.tolerance, r.uncertainty))
        };
        assert_eq!(read("a.csv"), Ok((None, 0.0)));
        assert_eq!(
            read("--uncertainty 1mm a.csv --tolerance 2m"),
            Ok((Some(2.0), 1e-3))
        );
        for bad in [
            "--tolerance 1mm",
            "a.csv b.csv",
            "a.csv --tolerance",
            "a.csv --tolerance 0.05",
            "a.csv --tolerance 0mm",
            "a.csv --tolerance -1mm",
            "a.csv --tolerance 1mm --tolerance 1mm",
            "a.csv --uncertainty 1km",
            "a.csv --uncertainty 1e-325mm",
            "a.csv --unit",
            "a.csv --unit yd",
            "a.csv --unit mm --unit cm",
            "a.csv --unit mm --tolerance 0",
        ] {
            assert!(read(bad).is_err(), "{bad}");
        }
    }
}
