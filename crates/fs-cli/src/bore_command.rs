//! `frankensim bore <bore.tsv>`: the resonances of a tube, from its bore.
//!
//! The file lists the tube from its input end, as segments (`x0_m x1_m r0_m r1_m`, with an
//! optional `length_m` that must agree) or as stations (`x_m` or `x_mm`, with `radius_m`,
//! `radius_mm`, `diameter_m` or `diameter_mm`; a size given twice must agree). These are the two
//! layouts of the `frankensim.brass-bore.v1` files under `data/instruments/geometry`; other
//! columns are read past. fs-duct makes the tube from cylinders and cones, fs-material makes the
//! air at the stated temperature, pressure and humidity, and fs-duct computes the input impedance
//! with Zwikker-Kosten wall losses and the chosen far end. The command scans a grid of
//! frequencies, refines each peak of |Z| and its half-power width with
//! [`fs_duct::resonance::refine_response_resonance`], and names the nearest note.

use std::f64::consts::{LN_2, TAU};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::Path;

use fs_duct::resonance::{ResonanceError, ResonanceOptions, refine_response_resonance};
use fs_duct::{
    Duct, FLANGED_MAX_KA, LS_MAX_KA, LossModel, LsQuadrature, Segment, Termination, input_impedance,
};
use fs_material::gas::GasState;
use fs_math::det;

use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) const SCHEMA: &str = "frankensim.bore.v1";
pub(crate) const USAGE: &str = "frankensim bore <bore.tsv> [--end open|flanged|closed] \
                                [--temperature <°C>] [--humidity <%>] [--pressure <kPa>] \
                                [--from <Hz>] [--to <Hz>] [--step <Hz>] [--ledger <ledger.db>]";
const BORE_SCHEMA: &str = "frankensim.brass-bore.v1";
const MAX_BORE_BYTES: usize = 4 * 1024 * 1024;
const MAX_ROWS: usize = 100_000;
/// Rows meet, stated lengths agree and a size given twice agrees to this distance, m.
const JOIN_M: f64 = 1e-6;
const DEFAULT_FROM_HZ: f64 = 20.0;
const DEFAULT_TO_HZ: f64 = 2000.0;
/// Points per octave of the default grid, a step of 12.5 cents: narrower than the half-power
/// width of a wind instrument's resonances.
const PER_OCTAVE: f64 = 96.0;
const MAX_GRID_POINTS: usize = 65_536;
/// Peaks refined; a scan that finds more says so.
const MAX_PEAKS: usize = 64;
/// Each peak and both of its half-power frequencies to 1e-6 of the frequency (0.002 cents), so
/// Q to within about 2e-6 Q of itself (6e-5 at Q 30). Within 1e-8 of the top of a trumpet
/// resonance of Q 30, |Z| falls by about 2e-13 of itself, within the rounding of an impedance
/// carried through 31 segments: the search there took the rounding for a second top and refused
/// peak 3 of the trumpet bore as not isolated (2026-12-29). At 1e-6 the fall is about 2e-9. The
/// width tolerance, 1e-2 of the bandwidth, is the coarser of the two below Q 1e4, so the search
/// refines each top in one pass.
/// fs-duct makes a second pass when it is the finer, and that pass takes the top from its own
/// last three samples only: a first-pass sample nearer the top then fails the one-peak check. At
/// 1e-4 that refused peak 5 of a closed tube, Q 128 (2026-12-30); a copy of the search refused
/// 5 to 23 % of tops placed across one bracket at Q 127 to 300, and none at 1e-2.
const PEAK: ResonanceOptions = ResonanceOptions {
    relative_frequency_tolerance: 1e-6,
    relative_bandwidth_tolerance: 1e-2,
    max_evaluations: 128,
};
/// Gauss-Legendre nodes of the Levine-Schwinger integrals: within 1e-3 of 512 nodes to ka 3.8
/// (fs-duct `dt_006`).
const LS_NODES: usize = 256;
const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B",
];
const LOSSES: &str = "Zwikker-Kosten viscous and thermal wall losses, Bessel form, at each \
                      frequency";
const PLAYS: &str = "A reed or the lips sound near these peaks; a flute, or a pipe blown across \
                     its open input, sounds near the minima between them.";
const NO_CLAIM: &str = "The bore's own resonances: plane waves in cylinders, spherical waves in \
                        cones and losses at smooth rigid walls, with an open end that radiates \
                        like a pipe of the mouth's radius, which a flaring bell only \
                        approximates. No tone holes, bends, wall vibration, mouthpiece flow or \
                        player: not the pitch a player will sound.";
const FIX: &str = "see `frankensim bore --help`; `frankensim bore \
                   data/instruments/geometry/trumpet-bach-strad37-authored-v1/bore-open.tsv` \
                   lists the resonances of a trumpet";

/// What closes the far end of the tube.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Open,
    Flanged,
    Closed,
}

impl End {
    fn name(self) -> &'static str {
        match self {
            End::Open => "open",
            End::Flanged => "flanged",
            End::Closed => "closed",
        }
    }

    fn model(self) -> &'static str {
        match self {
            End::Open => "open end radiating as a thin-walled unflanged pipe (Levine-Schwinger)",
            End::Flanged => "open end in an infinite flange (multimodal flanged-pipe load)",
            End::Closed => "rigid closed end",
        }
    }

    fn termination(self) -> Termination {
        match self {
            End::Open => Termination::UnflangedThinWall {
                quadrature: LsQuadrature { nodes: LS_NODES },
            },
            End::Flanged => Termination::FlangedOpen,
            End::Closed => Termination::Closed,
        }
    }

    /// The largest ka at the mouth that the end's load holds.
    fn ka_limit(self) -> Option<f64> {
        match self {
            End::Open => Some(*LS_MAX_KA),
            End::Flanged => Some(FLANGED_MAX_KA),
            End::Closed => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Request {
    file: OsString,
    end: End,
    temperature_c: f64,
    humidity_percent: f64,
    pressure_kpa: f64,
    from_hz: f64,
    to_hz: Option<f64>,
    /// A linear grid of this step; the default grid is logarithmic.
    step_hz: Option<f64>,
}

/// The tube a bore file describes.
#[derive(Debug, Clone, PartialEq)]
struct Bore {
    /// `segments` or `stations`.
    layout: &'static str,
    rows: usize,
    duct: Duct,
    length_m: f64,
    input_radius_m: f64,
    mouth_radius_m: f64,
}

/// One peak of |Z|. A peak whose half-power width cannot be measured keeps the grid's estimate
/// of its frequency and says why it has no Q.
struct Peak {
    frequency_hz: f64,
    impedance_pa_s_m3: f64,
    q: Result<f64, String>,
}

struct Answer {
    bore: Bore,
    gas: GasState,
    from_hz: f64,
    to_hz: f64,
    /// Where the end's load stops holding, Hz.
    limit_hz: Option<f64>,
    grid_points: usize,
    evaluations: usize,
    peaks: Vec<Peak>,
    /// More peaks lie in the range than [`MAX_PEAKS`].
    truncated: bool,
}

fn number_of(flag: &str, value: Option<&OsString>) -> Result<f64, String> {
    let text = value
        .and_then(|value| value.to_str())
        .ok_or_else(|| format!("{flag} needs a number"))?;
    text.parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("{flag} takes a number, not `{text}`"))
}

fn positive(flag: &str, value: Option<&OsString>) -> Result<f64, String> {
    let number = number_of(flag, value)?;
    if number > 0.0 {
        Ok(number)
    } else {
        Err(format!("{flag} takes a number above zero, not {number}"))
    }
}

fn request(args: &[OsString]) -> Result<Request, String> {
    let mut file: Option<OsString> = None;
    let mut end = None;
    let mut temperature = None;
    let mut humidity = None;
    let mut pressure = None;
    let mut from = None;
    let mut to = None;
    let mut step = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let repeated = match arg.to_str() {
            Some("--end") => {
                let value = match rest.next().and_then(|value| value.to_str()) {
                    Some("open") => End::Open,
                    Some("flanged") => End::Flanged,
                    Some("closed") => End::Closed,
                    other => {
                        return Err(format!(
                            "--end is `open`, `flanged` or `closed`, not `{}`",
                            other.unwrap_or("")
                        ));
                    }
                };
                end.replace(value).is_some()
            }
            Some("--temperature") => temperature
                .replace(number_of("--temperature", rest.next())?)
                .is_some(),
            Some("--humidity") => {
                let percent = number_of("--humidity", rest.next())?;
                if !(0.0..=100.0).contains(&percent) {
                    return Err(format!(
                        "--humidity is a relative humidity from 0 to 100 %, not {percent}"
                    ));
                }
                humidity.replace(percent).is_some()
            }
            Some("--pressure") => pressure
                .replace(positive("--pressure", rest.next())?)
                .is_some(),
            Some("--from") => from.replace(positive("--from", rest.next())?).is_some(),
            Some("--to") => to.replace(positive("--to", rest.next())?).is_some(),
            Some("--step") => step.replace(positive("--step", rest.next())?).is_some(),
            Some(flag) if flag.starts_with("--") => {
                return Err(format!("`{flag}` is not an option of this command"));
            }
            _ if file.is_some() => {
                return Err("it reads one bore file at a time".to_owned());
            }
            _ => {
                file = Some(arg.clone());
                false
            }
        };
        if repeated {
            return Err(format!("`{}` is given twice", arg.to_string_lossy()));
        }
    }
    let file = file.ok_or("it needs a bore file: segments or stations from the input end")?;
    let from_hz = from.unwrap_or(DEFAULT_FROM_HZ);
    if let Some(to_hz) = to {
        if to_hz <= from_hz {
            return Err(format!(
                "--to {to_hz} Hz must be above the bottom of the scan, {from_hz} Hz"
            ));
        }
    }
    Ok(Request {
        file,
        end: end.unwrap_or(End::Open),
        temperature_c: temperature.unwrap_or(20.0),
        humidity_percent: humidity.unwrap_or(0.0),
        pressure_kpa: pressure.unwrap_or(101.325),
        from_hz,
        to_hz: to,
        step_hz: step,
    })
}

/// A cylinder when the two radii are the same, otherwise a cone.
fn piece(inlet_radius: f64, outlet_radius: f64, length: f64) -> Segment {
    if inlet_radius == outlet_radius {
        Segment::Cylinder {
            radius: inlet_radius,
            length,
        }
    } else {
        Segment::Cone {
            inlet_radius,
            outlet_radius,
            length,
        }
    }
}

fn finish(
    layout: &'static str,
    rows: usize,
    segments: Vec<Segment>,
    length_m: f64,
) -> Result<Bore, String> {
    let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
        return Err("the bore has no length: every station is at the same place".to_owned());
    };
    let input_radius_m = first.inlet_radius();
    let mouth_radius_m = last.outlet_radius();
    Ok(Bore {
        layout,
        rows,
        duct: Duct { segments },
        length_m,
        input_radius_m,
        mouth_radius_m,
    })
}

/// Read a bore file into a tube.
fn read_bore(text: &str) -> Result<Bore, String> {
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(index, line)| (index + 1, line.trim()))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'));
    let (mut number, mut line) = lines.next().ok_or("the file is empty")?;
    if line.starts_with("frankensim.") {
        if line != BORE_SCHEMA {
            return Err(format!(
                "line {number}: `{line}` is not a bore schema; this reads {BORE_SCHEMA}"
            ));
        }
        (number, line) = lines
            .next()
            .ok_or("the file holds its schema line and nothing else")?;
    }
    let header_line = number;
    let header: Vec<&str> = line.split_whitespace().collect();
    let column = |name: &str| header.iter().position(|&column| column == name);
    let mut table: Vec<(usize, Vec<&str>)> = Vec::new();
    for (number, line) in lines {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != header.len() {
            return Err(format!(
                "line {number}: {} fields under a header of {}",
                fields.len(),
                header.len()
            ));
        }
        if table.len() == MAX_ROWS {
            return Err(format!("more than {MAX_ROWS} rows"));
        }
        table.push((number, fields));
    }
    if table.is_empty() {
        return Err(format!("line {header_line}: a header and no rows"));
    }
    let value = |number: usize, fields: &[&str], index: usize| -> Result<f64, String> {
        fields[index]
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                format!(
                    "line {number}: {} is `{}`, not a number",
                    header[index], fields[index]
                )
            })
    };

    if let (Some(x0), Some(x1), Some(r0), Some(r1)) = (
        column("x0_m"),
        column("x1_m"),
        column("r0_m"),
        column("r1_m"),
    ) {
        let stated_length = column("length_m");
        let mut segments = Vec::with_capacity(table.len());
        let mut start = 0.0;
        let mut previous_end: Option<f64> = None;
        for (number, fields) in &table {
            let (number, fields) = (*number, fields.as_slice());
            let (a, b) = (value(number, fields, x0)?, value(number, fields, x1)?);
            let (ra, rb) = (value(number, fields, r0)?, value(number, fields, r1)?);
            if b <= a {
                return Err(format!(
                    "line {number}: the segment ends at {b} m, not after its start at {a} m"
                ));
            }
            if ra <= 0.0 || rb <= 0.0 {
                return Err(format!(
                    "line {number}: radii are above zero, not {ra} and {rb} m"
                ));
            }
            match previous_end {
                None => start = a,
                Some(end) if (a - end).abs() > JOIN_M => {
                    return Err(format!(
                        "line {number}: the segment starts at {a} m, {:.6} mm from where the one \
                         before ends",
                        (a - end) * 1e3
                    ));
                }
                Some(_) => {}
            }
            if let Some(index) = stated_length {
                let stated = value(number, fields, index)?;
                if (stated - (b - a)).abs() > JOIN_M {
                    return Err(format!(
                        "line {number}: length_m {stated} disagrees with x1_m - x0_m = {}",
                        b - a
                    ));
                }
            }
            previous_end = Some(b);
            segments.push(piece(ra, rb, b - a));
        }
        let end = previous_end.unwrap_or(start);
        return finish("segments", table.len(), segments, end - start);
    }

    let position = column("x_m")
        .map(|index| (index, 1.0))
        .or_else(|| column("x_mm").map(|index| (index, 1000.0)));
    let sizes: Vec<(usize, f64)> = [
        ("radius_m", 1.0),
        ("radius_mm", 1000.0),
        ("diameter_m", 2.0),
        ("diameter_mm", 2000.0),
    ]
    .iter()
    .filter_map(|&(name, divisor)| column(name).map(|index| (index, divisor)))
    .collect();
    let (Some((x_index, x_divisor)), Some(&(r_index, r_divisor))) = (position, sizes.first())
    else {
        return Err(format!(
            "line {header_line}: the header names neither segments (x0_m x1_m r0_m r1_m) nor \
             stations (x_m or x_mm, with radius_m, radius_mm, diameter_m or diameter_mm)"
        ));
    };
    let mut stations: Vec<(f64, f64)> = Vec::with_capacity(table.len());
    for (number, fields) in &table {
        let (number, fields) = (*number, fields.as_slice());
        let x = value(number, fields, x_index)? / x_divisor;
        let radius = value(number, fields, r_index)? / r_divisor;
        if radius <= 0.0 {
            return Err(format!(
                "line {number}: the radius is above zero, not {radius} m"
            ));
        }
        for &(index, divisor) in &sizes[1..] {
            let other = value(number, fields, index)? / divisor;
            if (other - radius).abs() > JOIN_M {
                return Err(format!(
                    "line {number}: {} gives a radius of {other} m, {} gives {radius} m",
                    header[index], header[r_index]
                ));
            }
        }
        if let Some(&(before, _)) = stations.last() {
            if x < before {
                return Err(format!(
                    "line {number}: the station at {x} m comes before the one above it, at \
                     {before} m"
                ));
            }
        }
        stations.push((x, radius));
    }
    if stations.len() < 2 {
        return Err("a bore needs two stations or more".to_owned());
    }
    // Two stations at one place are a step in the bore.
    let segments: Vec<Segment> = stations
        .windows(2)
        .filter(|pair| pair[1].0 > pair[0].0)
        .map(|pair| piece(pair[0].1, pair[1].1, pair[1].0 - pair[0].0))
        .collect();
    let length_m = stations[stations.len() - 1].0 - stations[0].0;
    finish("stations", table.len(), segments, length_m)
}

fn air(request: &Request) -> Result<GasState, String> {
    GasState::try_new_moist_air(
        request.temperature_c + 273.15,
        request.pressure_kpa * 1e3,
        request.humidity_percent / 100.0,
    )
    .map_err(|error| format!("the air cannot be made: {error}"))
}

/// The scan's frequencies, Hz: logarithmic, or linear when a step is given.
fn grid(from_hz: f64, to_hz: f64, step_hz: Option<f64>) -> Result<Vec<f64>, String> {
    let span = det::ln(to_hz / from_hz);
    let intervals = match step_hz {
        Some(step) => ((to_hz - from_hz) / step).ceil(),
        None => (span / LN_2 * PER_OCTAVE).ceil(),
    };
    if !(intervals >= 2.0 && intervals < MAX_GRID_POINTS as f64) {
        return Err(format!(
            "the scan from {from_hz} to {to_hz} Hz would take {intervals} steps, and it takes 2 to \
             {}: change --from, --to or --step",
            MAX_GRID_POINTS - 1
        ));
    }
    let count = intervals as usize;
    Ok((0..=count)
        .map(|index| {
            let frequency = match step_hz {
                Some(step) => from_hz + index as f64 * step,
                None => from_hz * det::exp(span * index as f64 / count as f64),
            };
            frequency.min(to_hz)
        })
        .collect())
}

/// Index of the smallest magnitude in `start..stop`.
fn lowest(magnitudes: &[f64], start: usize, stop: usize) -> usize {
    (start..stop).fold(start, |best, index| {
        if magnitudes[index] < magnitudes[best] {
            index
        } else {
            best
        }
    })
}

/// The grid's estimate of a peak: the vertex of the parabola through the log magnitudes at the
/// peak and its two neighbours, in the grid's own coordinate.
fn vertex(grid: &[f64], magnitudes: &[f64], index: usize, logarithmic: bool) -> f64 {
    let (left, centre, right) = (
        magnitudes[index - 1],
        magnitudes[index],
        magnitudes[index + 1],
    );
    if left <= 0.0 || right <= 0.0 {
        return grid[index];
    }
    let (a, b, c) = (det::ln(left), det::ln(centre), det::ln(right));
    let curvature = a - 2.0 * b + c;
    let shift = if curvature < 0.0 {
        0.5 * (a - c) / curvature
    } else {
        0.0
    };
    if logarithmic {
        grid[index] * det::exp(shift * det::ln(grid[index + 1] / grid[index]))
    } else {
        grid[index] + shift * (grid[index + 1] - grid[index])
    }
}

fn unresolved(error: &ResonanceError) -> String {
    match error {
        ResonanceError::HalfPowerNotBracketed { lower } => format!(
            "its {} side does not fall to half power before the next resonance",
            if *lower { "lower" } else { "upper" }
        ),
        ResonanceError::NotIsolated => "it is not alone between its neighbouring minima".to_owned(),
        other => other.to_string(),
    }
}

/// The nearest equal-tempered note at A4 = 440 Hz, and the cents from it.
fn note(frequency_hz: f64) -> (String, f64) {
    let semitones = 12.0 * det::ln(frequency_hz / 440.0) / LN_2;
    let nearest = semitones.round();
    let midi = 69 + nearest as i64;
    let name = format!(
        "{}{}",
        NOTE_NAMES[midi.rem_euclid(12) as usize],
        midi.div_euclid(12) - 1
    );
    (name, 100.0 * (semitones - nearest))
}

fn measure(text: &str, request: &Request) -> Result<Answer, String> {
    let bore = read_bore(text)?;
    let gas = air(request)?;
    let limit_hz = request
        .end
        .ka_limit()
        .map(|ka| ka * gas.sound_speed / (TAU * bore.mouth_radius_m));
    let to_hz = match (request.to_hz, limit_hz) {
        (Some(to_hz), Some(limit)) if to_hz >= limit => {
            return Err(format!(
                "the {} end's load holds below ka {:.4} at the {:.2} mm mouth, that is below \
                 {limit:.1} Hz: give --to below it",
                request.end.name(),
                limit * TAU * bore.mouth_radius_m / gas.sound_speed,
                bore.mouth_radius_m * 1e3
            ));
        }
        (Some(to_hz), _) => to_hz,
        (None, Some(limit)) => DEFAULT_TO_HZ.min(0.99 * limit),
        (None, None) => DEFAULT_TO_HZ,
    };
    if to_hz <= request.from_hz {
        return Err(format!(
            "the scan would run from {} Hz up to {to_hz:.1} Hz: --from must be below the top",
            request.from_hz
        ));
    }
    let grid = grid(request.from_hz, to_hz, request.step_hz)?;
    let termination = request.end.termination();
    let mut evaluations = 0_usize;
    let mut impedance_at = |omega: f64| {
        evaluations += 1;
        input_impedance(&bore.duct, &gas, omega, LossModel::Bessel, termination)
            .map(|response| response.impedance)
    };
    let mut magnitudes = Vec::with_capacity(grid.len());
    for &frequency in &grid {
        let magnitude = impedance_at(TAU * frequency)
            .map_err(|error| format!("at {frequency:.3} Hz: {error}"))?
            .abs();
        if !magnitude.is_finite() {
            return Err(format!("at {frequency:.3} Hz the impedance is not finite"));
        }
        magnitudes.push(magnitude);
    }
    let maxima: Vec<usize> = (1..grid.len() - 1)
        .filter(|&index| {
            magnitudes[index] > magnitudes[index - 1] && magnitudes[index] > magnitudes[index + 1]
        })
        .collect();
    let mut peaks = Vec::with_capacity(maxima.len().min(MAX_PEAKS));
    for (k, &index) in maxima.iter().enumerate().take(MAX_PEAKS) {
        let lower = if k == 0 { 0 } else { maxima[k - 1] };
        let upper = maxima.get(k + 1).copied().unwrap_or(grid.len() - 1);
        let left = lowest(&magnitudes, lower, index);
        let right = lowest(&magnitudes, index + 1, upper + 1);
        let refined = refine_response_resonance(
            [TAU * grid[left], TAU * grid[right]],
            PEAK,
            &mut impedance_at,
            || false,
        );
        peaks.push(match refined {
            Ok(found) => Peak {
                frequency_hz: found.angular_frequency_rad_s / TAU,
                impedance_pa_s_m3: found.response.abs(),
                q: Ok(found.bandwidth_quality_factor),
            },
            Err(error) => Peak {
                frequency_hz: vertex(&grid, &magnitudes, index, request.step_hz.is_none()),
                impedance_pa_s_m3: magnitudes[index],
                q: Err(unresolved(&error)),
            },
        });
    }
    Ok(Answer {
        bore,
        gas,
        from_hz: request.from_hz,
        to_hz,
        limit_hz,
        grid_points: grid.len(),
        evaluations,
        truncated: maxima.len() > MAX_PEAKS,
        peaks,
    })
}

fn num(value: f64) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_owned()
    }
}

fn string(value: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, value);
    out
}

fn object(fields: &[(&str, String)]) -> String {
    let mut out = String::from("{");
    for (index, (name, value)) in fields.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        push_json_string(&mut out, name);
        out.push(':');
        out.push_str(value);
    }
    out.push('}');
    out
}

/// The JSON document the ledger keeps.
fn document(name: &str, request: &Request, answer: &Answer) -> String {
    let peaks: Vec<String> = answer
        .peaks
        .iter()
        .enumerate()
        .map(|(index, peak)| {
            let (note_name, cents) = note(peak.frequency_hz);
            let mut fields = vec![
                ("n", (index + 1).to_string()),
                ("frequency_hz", num(peak.frequency_hz)),
                ("impedance_pa_s_m3", num(peak.impedance_pa_s_m3)),
                ("note", string(&note_name)),
                ("cents", num(cents)),
            ];
            match &peak.q {
                Ok(q) => fields.push(("q", num(*q))),
                Err(reason) => fields.push(("q_not_computed", string(reason))),
            }
            object(&fields)
        })
        .collect();
    let grid = match request.step_hz {
        Some(step) => object(&[("kind", string("linear")), ("step_hz", num(step))]),
        None => object(&[
            ("kind", string("logarithmic")),
            ("points_per_octave", num(PER_OCTAVE)),
        ]),
    };
    let bore = &answer.bore;
    let mut out = object(&[
        ("schema", string(SCHEMA)),
        ("bore", string(name)),
        ("layout", string(bore.layout)),
        ("rows", bore.rows.to_string()),
        ("segments", bore.duct.segments.len().to_string()),
        ("length_m", num(bore.length_m)),
        ("input_radius_m", num(bore.input_radius_m)),
        ("mouth_radius_m", num(bore.mouth_radius_m)),
        (
            "air",
            object(&[
                ("temperature_c", num(request.temperature_c)),
                ("pressure_kpa", num(request.pressure_kpa)),
                ("relative_humidity_percent", num(request.humidity_percent)),
                ("sound_speed_m_s", num(answer.gas.sound_speed)),
                ("density_kg_m3", num(answer.gas.density)),
            ]),
        ),
        ("losses", string(LOSSES)),
        ("end", string(request.end.name())),
        ("end_model", string(request.end.model())),
        (
            "end_limit_hz",
            answer.limit_hz.map_or_else(|| "null".to_owned(), num),
        ),
        ("from_hz", num(answer.from_hz)),
        ("to_hz", num(answer.to_hz)),
        ("grid", grid),
        ("grid_points", answer.grid_points.to_string()),
        ("evaluations", answer.evaluations.to_string()),
        (
            "notes",
            string("nearest equal-tempered note at A4 = 440 Hz"),
        ),
        ("peaks", format!("[{}]", peaks.join(","))),
        ("truncated", answer.truncated.to_string()),
        ("plays", string(PLAYS)),
        ("no_claim", string(NO_CLAIM)),
    ]);
    out.push('\n');
    out
}

/// The lines the terminal shows.
fn display(name: &str, request: &Request, answer: &Answer) -> String {
    let mut out = String::new();
    let bore = &answer.bore;
    let pieces = if bore.layout == "segments" {
        format!("{} segments", bore.rows)
    } else {
        format!("{} stations", bore.rows)
    };
    let _ = writeln!(
        out,
        "bore: {name}, {pieces}, {:.4} m long, input radius {:.2} mm, mouth radius {:.2} mm",
        bore.length_m,
        bore.input_radius_m * 1e3,
        bore.mouth_radius_m * 1e3
    );
    let _ = writeln!(
        out,
        "  air at {:.1} °C, {:.3} kPa, {:.0} % humidity: sound speed {:.2} m/s, density {:.4} \
         kg/m³",
        request.temperature_c,
        request.pressure_kpa,
        request.humidity_percent,
        answer.gas.sound_speed,
        answer.gas.density
    );
    let _ = writeln!(out, "  {}; {LOSSES}", request.end.model());
    if answer.peaks.is_empty() {
        let _ = writeln!(
            out,
            "  no peak of input impedance from {:.1} to {:.1} Hz",
            answer.from_hz, answer.to_hz
        );
    } else {
        let _ = writeln!(
            out,
            "  peaks of input impedance from {:.1} to {:.1} Hz, notes at A4 = 440 Hz:",
            answer.from_hz, answer.to_hz
        );
        for (index, peak) in answer.peaks.iter().enumerate() {
            let (note_name, cents) = note(peak.frequency_hz);
            let q = match &peak.q {
                Ok(q) => format!("Q {q:.1}"),
                Err(reason) => format!("no Q: {reason}"),
            };
            let _ = writeln!(
                out,
                "  {:>3}  {:>9.2} Hz  {note_name:<4} {cents:>+4.0} cents  |Z| {:>9.2} MPa·s/m³  {q}",
                index + 1,
                peak.frequency_hz,
                peak.impedance_pa_s_m3 / 1e6
            );
        }
        if answer.truncated {
            let _ = writeln!(
                out,
                "  more peaks lie above these {MAX_PEAKS}: raise --from or lower --to"
            );
        }
    }
    let _ = writeln!(out, "  {PLAYS}");
    let _ = writeln!(out, "  {NO_CLAIM}");
    out
}

fn read_file(path: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open `{}`: {error}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_BORE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read `{}`: {error}", path.display()))?;
    if bytes.len() > MAX_BORE_BYTES {
        return Err(format!(
            "`{}` is larger than {} MiB",
            path.display(),
            MAX_BORE_BYTES / (1024 * 1024)
        ));
    }
    String::from_utf8(bytes).map_err(|_| format!("`{}` is not UTF-8 text", path.display()))
}

/// Find the resonances of the bore the arguments name. The JSON document goes to stdout for the
/// ledger; in text mode `display_text` receives the short answer the terminal shows.
pub(crate) fn run(
    args: &[OsString],
    mode: OutputMode,
    display_text: &mut Option<String>,
) -> CommandOutput {
    let refused = |class, what: String, fix: &str| {
        refusal(
            mode,
            class,
            &Diagnostic::new("bore", "cli-bore", what, fix),
            None,
        )
    };
    let request = match request(args) {
        Ok(request) => request,
        Err(reason) => return refused(exit::USAGE, reason, USAGE),
    };
    let path = Path::new(&request.file);
    let text = match read_file(path) {
        Ok(text) => text,
        Err(reason) => return refused(exit::INPUT, reason, USAGE),
    };
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    match measure(&text, &request) {
        Ok(answer) => {
            *display_text = (mode == OutputMode::Text).then(|| display(&name, &request, &answer));
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: document(&name, &request, &answer),
                stderr: String::new(),
            }
        }
        Err(reason) => refused(exit::INPUT, format!("`{}`: {reason}", path.display()), FIX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_read::JsonValue;

    fn ask(words: &[&str]) -> Result<Request, String> {
        let args: Vec<OsString> = words.iter().map(OsString::from).collect();
        request(&args)
    }

    fn scan(text: &str, words: &[&str]) -> Answer {
        let mut all = vec!["bore.tsv"];
        all.extend_from_slice(words);
        let asked = ask(&all).expect("request");
        measure(text, &asked).unwrap_or_else(|reason| panic!("{reason}"))
    }

    fn repository_file(path: &str) -> String {
        format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
    }

    /// G2: a tube closed at both ends resonates at n c / 2L, lowered by its wall losses. To first
    /// order in 1/r_v the wavenumber is (ω/c)(1 + δ), δ = (1 + (γ - 1)/√Pr) / (√2 r_v) with
    /// r_v = a √(ρω/μ), so the peaks fall at n c / (2L (1 + δ)) and their half-power width gives
    /// Q = (1 + δ) / 2δ. An independent Bessel-form model of this tube put the peaks within
    /// 4e-5 of these frequencies and Q within 1.3 %.
    #[test]
    fn a_closed_tube_resonates_where_its_wall_losses_put_it() {
        let (length, radius) = (0.5, 0.01);
        let answer = scan(
            "x_m\tradius_m\n0\t0.01\n0.5\t0.01\n",
            &["--end", "closed", "--from", "100", "--to", "1800"],
        );
        let gas = &answer.gas;
        assert_eq!(answer.peaks.len(), 5);
        for (index, peak) in answer.peaks.iter().enumerate() {
            let n = (index + 1) as f64;
            let omega = TAU * peak.frequency_hz;
            let shear = radius * det::sqrt(gas.density * omega / gas.dynamic_viscosity);
            let delta =
                (1.0 + (gas.gamma - 1.0) / det::sqrt(gas.prandtl)) / (det::sqrt(2.0) * shear);
            let lossless = n * gas.sound_speed / (2.0 * length);
            let expected = lossless / (1.0 + delta);
            assert!(
                (peak.frequency_hz / expected - 1.0).abs() < 5e-4,
                "peak {n}: {} Hz, expected {expected} Hz",
                peak.frequency_hz
            );
            assert!(
                lossless / peak.frequency_hz - 1.0 > 2e-3,
                "peak {n}: the losses lower it from {lossless} Hz"
            );
            let q = *peak.q.as_ref().expect("a resolved width");
            let q_expected = (1.0 + delta) / (2.0 * delta);
            assert!(
                (q / q_expected - 1.0).abs() < 0.03,
                "peak {n}: Q {q}, expected {q_expected}"
            );
        }
    }

    /// The trumpet bore in the repository: the flare and the mouthpiece pull the odd resonances
    /// of a tube closed at one end into the near-harmonic series 2 : 3 : 4 : 5 : 6 of a missing
    /// fundamental that a brass player plays on, with the lowest resonance far below it. An
    /// independent stepped-cylinder model of the file (low-ka radiation) put peaks 3 to 6 within
    /// 1.4 % of that series and the lowest at 0.72 of its fundamental.
    #[test]
    fn the_trumpet_bore_has_the_harmonic_series_of_a_brass_instrument() {
        let file = repository_file(
            "data/instruments/geometry/trumpet-bach-strad37-authored-v1/bore-open.tsv",
        );
        let args: Vec<OsString> = [file.as_str(), "--to", "1000"]
            .iter()
            .map(OsString::from)
            .collect();
        let mut display_text = None;
        let output = run(&args, OutputMode::Text, &mut display_text);
        assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
        let document = JsonValue::parse(&output.stdout).expect("json");
        assert_eq!(
            document.get("schema").and_then(JsonValue::as_str),
            Some(SCHEMA)
        );
        let peaks = document
            .get("peaks")
            .and_then(JsonValue::as_array)
            .expect("peaks");
        let frequencies: Vec<f64> = peaks
            .iter()
            .map(|peak| {
                peak.get("frequency_hz")
                    .and_then(JsonValue::as_f64)
                    .expect("frequency")
            })
            .collect();
        assert!(frequencies.len() >= 7, "{frequencies:?}");
        let fundamental = frequencies[1] / 2.0;
        for (index, frequency) in frequencies.iter().enumerate().take(6).skip(2) {
            let harmonic = (index + 1) as f64;
            assert!(
                (frequency / (harmonic * fundamental) - 1.0).abs() < 0.03,
                "peak {}: {frequency} Hz against {} Hz: {frequencies:?}",
                index + 1,
                harmonic * fundamental
            );
        }
        assert!(
            frequencies[0] / fundamental < 0.85,
            "the lowest resonance sits far below the series: {frequencies:?}"
        );
        // An independent model of the file (stepped cylinders, Keefe's wall losses, low-ka
        // radiation, fs-duct's peak search ported to it) measures the Q of all eight peaks below
        // 1000 Hz, 16 to 41, within 89 evaluations. The peaks of the series must have theirs;
        // any other has one or says why it has none.
        for (index, peak) in peaks[..7].iter().enumerate() {
            let q = peak.get("q").and_then(JsonValue::as_f64);
            let why = peak.get("q_not_computed").and_then(JsonValue::as_str);
            let series = (2..6).contains(&index);
            assert!(
                q.is_some_and(|q| q > 2.0) || (!series && why.is_some()),
                "peak {}: Q {q:?}, {why:?}: {frequencies:?}",
                index + 1
            );
        }
        let text = display_text.expect("display");
        assert!(
            text.starts_with("bore: bore-open.tsv, 31 segments, 1.4187 m long"),
            "{text}"
        );
        assert!(text.contains("Levine-Schwinger"), "{text}");
    }

    /// A tube written as segments, as stations in metres and as stations in millimetres is the
    /// same tube; the repository's tuba, stations with a part and a status for each, reads whole.
    #[test]
    fn bore_files_in_either_layout_describe_the_same_tube() {
        let segments = "frankensim.brass-bore.v1\n\
                        kind\tsegment\tx0_m\tx1_m\tr0_m\tr1_m\tlength_m\n\
                        seg\t0\t0\t0.125\t0.01\t0.015\t0.125\n\
                        seg\t1\t0.125\t0.5\t0.015\t0.015\t0.375\n";
        let stations =
            "# a cone into a cylinder\nx_m\tradius_m\n0\t0.01\n0.125\t0.015\n0.5\t0.015\n";
        let millimetres = "x_mm diameter_mm\n0 20\n125 30\n500 30\n";
        let one = read_bore(segments).expect("segments");
        let two = read_bore(stations).expect("stations");
        let three = read_bore(millimetres).expect("millimetres");
        assert_eq!(
            one.duct.segments,
            vec![
                Segment::Cone {
                    inlet_radius: 0.01,
                    outlet_radius: 0.015,
                    length: 0.125
                },
                Segment::Cylinder {
                    radius: 0.015,
                    length: 0.375
                },
            ]
        );
        assert_eq!(one.duct, two.duct);
        assert_eq!(two.duct, three.duct);
        assert_eq!(
            (one.layout, two.layout, two.rows),
            ("segments", "stations", 3)
        );
        assert_eq!(
            (one.length_m, one.input_radius_m, one.mouth_radius_m),
            (0.5, 0.01, 0.015)
        );
        let tuba = std::fs::read_to_string(repository_file(
            "data/instruments/geometry/tuba-mirafone-186-cc-authored-v1/bore.tsv",
        ))
        .expect("the tuba file");
        let tuba = read_bore(&tuba).expect("the tuba reads");
        assert_eq!(
            (tuba.layout, tuba.rows, tuba.duct.segments.len()),
            ("stations", 68, 67)
        );
        assert!((tuba.length_m - 5.0041).abs() < 1e-12, "{}", tuba.length_m);
        assert_eq!(tuba.mouth_radius_m, 0.225);
    }

    #[test]
    fn notes_are_named_from_a_440_hz() {
        for (frequency, name) in [
            (440.0, "A4"),
            (261.625_565_300_598_6, "C4"),
            (233.081_880_759_044_96, "Bb3"),
            (27.5, "A0"),
            (4186.009_044_809_578, "C8"),
        ] {
            let (found, cents) = note(frequency);
            assert_eq!(found, name);
            assert!(cents.abs() < 1e-6, "{frequency}: {cents}");
        }
        let (found, cents) = note(450.0);
        assert_eq!(found, "A4");
        assert!((cents - 38.905_773).abs() < 1e-5, "{cents}");
        let (found, cents) = note(460.0);
        assert_eq!(found, "Bb4");
        assert!((cents + 23.043_595).abs() < 1e-5, "{cents}");
    }

    /// What it cannot compute faithfully is refused, with the reason.
    #[test]
    fn requests_and_bores_it_cannot_use_are_refused() {
        for (words, expected) in [
            (&[][..], "needs a bore file"),
            (&["a.tsv", "b.tsv"][..], "one bore file"),
            (
                &["a.tsv", "--end", "bell"][..],
                "`open`, `flanged` or `closed`",
            ),
            (&["a.tsv", "--from", "0"][..], "above zero"),
            (
                &["a.tsv", "--from", "500", "--to", "400"][..],
                "must be above",
            ),
            (&["a.tsv", "--humidity", "120"][..], "0 to 100"),
            (&["a.tsv", "--step", "fine"][..], "not `fine`"),
            (&["a.tsv", "--to", "900", "--to", "800"][..], "given twice"),
            (&["a.tsv", "--wet"][..], "not an option"),
        ] {
            let reason = ask(words).unwrap_err();
            assert!(reason.contains(expected), "{words:?}: {reason}");
        }
        for (text, expected) in [
            ("", "empty"),
            ("# a comment\n", "empty"),
            (
                "frankensim.kitchen.v1\nx_m radius_m\n0 0.01\n1 0.01\n",
                "not a bore schema",
            ),
            ("frankensim.brass-bore.v1\n", "nothing else"),
            ("x_m width_m\n0 0.01\n1 0.01\n", "names neither"),
            ("x_m radius_m\n", "no rows"),
            ("x_m radius_m\n0 0.01\n", "two stations"),
            ("x_m radius_m\n0 0.01\n0 0.02\n", "no length"),
            ("x_m radius_m\n0 0.01\n1\n", "fields under a header"),
            ("x_m radius_m\n0 0.01\n1 wide\n", "not a number"),
            ("x_m radius_m\n0 0.01\n1 -0.01\n", "above zero"),
            ("x_m radius_m\n0.5 0.01\n0.2 0.01\n", "comes before"),
            (
                "x_m radius_m diameter_m\n0 0.01 0.02\n1 0.01 0.03\n",
                "gives a radius",
            ),
            (
                "x0_m x1_m r0_m r1_m\n0 0.2 0.01 0.01\n0.3 0.5 0.01 0.01\n",
                "where the one before",
            ),
            (
                "x0_m x1_m r0_m r1_m length_m\n0 0.2 0.01 0.01 0.25\n",
                "disagrees",
            ),
            (
                "x0_m x1_m r0_m r1_m\n0.2 0.2 0.01 0.01\n",
                "not after its start",
            ),
        ] {
            let reason = read_bore(text).unwrap_err();
            assert!(reason.contains(expected), "{text:?}: {reason}");
        }
        let cylinder = "x_m radius_m\n0 0.01\n0.5 0.01\n";
        for (words, expected) in [
            (&["a.tsv", "--to", "50000"][..], "give --to below"),
            (&["a.tsv", "--from", "3000"][..], "--from must be below"),
            (&["a.tsv", "--step", "0.001"][..], "steps"),
            (
                &["a.tsv", "--temperature", "-300"][..],
                "the air cannot be made",
            ),
        ] {
            let asked = ask(words).expect("request");
            let reason = measure(cylinder, &asked).err().expect("refused");
            assert!(reason.contains(expected), "{words:?}: {reason}");
        }
        let missing = [OsString::from("no/such/bore.tsv")];
        let output = run(&missing, OutputMode::Json, &mut None);
        assert_eq!(output.exit_code, exit::INPUT);
    }
}
