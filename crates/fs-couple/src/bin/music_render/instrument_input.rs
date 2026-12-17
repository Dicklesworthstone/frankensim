//! `music_render instrument`: a wind description lowered in Rust to the reed card `wind` renders
//! (bead rc-1109 .12.1). The description is `frankensim.wind-description.v1` with its specimen
//! tables and fingering chart, as in `data/instruments/descriptions/<family>/description.tsv`.
//!
//! ```text
//! music_render instrument DESCRIPTION.tsv FINGERING OUT.wav [--format v1|v2] [wind options]
//! music_render instrument DESCRIPTION.tsv --lower OUTDIR
//! music_render instrument DESCRIPTION.tsv --lower-v2 OUTDIR
//! music_render instrument DESCRIPTION.tsv --impedance FINGERING LOW_HZ HIGH_HZ POINTS TEMPERATURE_K STATIC_PA SUBDIVISIONS [--described-holes]
//! ```
//!
//! The first form lowers one fingering (defaulting to named, dimensioned
//! `frankensim-reed-performance-v2`; `--format v1` emits positional v1) and writes its card beside
//! OUT.wav as OUT.performance. That file is refused if it already exists. Gas source packs and
//! policy may live in the description (`environment.gas_component.<species>`, `environment.gas_water`,
//! `environment.gas_phase`, or `environment.gas_record`); CLI `--gas-*` flags override them when
//! supplied. It then renders the card through `music_render wind`, so the description and the card
//! give the same WAV byte for byte. `--lower` writes every fingering's v1 card and `index.tsv` byte
//! for byte against `data/instruments/descriptions/lower_reed_performance.py`; `--lower-v2` writes
//! the named, dimensioned v2 cards and `index.tsv`.
//!
//! Paths inside the description are relative to the working directory, the repository root. Nothing
//! is defaulted: a missing key, wrong unit, specimen row or chart column refuses with its name.
//! The per-note rows (`at.<fingering>.<key>`, `-` for no row) and the extra fingerings
//! (`fingering.<name>`) are documented in the Python lowerer's header.

use fs_couple::render::schedule::reed::{REED_PERFORMANCE_SCHEMA, REED_PERFORMANCE_SCHEMA_V2};
use fs_duct::profile::gas_field::GasFieldDuct;
use fs_duct::{
    Duct, HoleState, LossModel, OpenHoleInteraction, Segment, Termination, impedance_peaks,
    impedance_sweep,
};
use fs_material::gas::{GasSpec, GasState};
use fs_material::gas_species::input::ThermochemicalPhase;
use fs_qty::chemistry::SpeciesId;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};

const DESCRIPTION_SCHEMA: &str = "frankensim.wind-description.v1";
const CM_H2O_PA: f64 = 98.0665;
const FLAT_NAME: [&str; 12] = [
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
];
const PER_NOTE_KEYS: [&str; 12] = [
    "reed.lay_stiffness",
    "reed.channel_length_m",
    "reed.rest_opening_m",
    "reed.width_m",
    "reed.closing_pressure_pa",
    "reed.mass_kg",
    "reed.stiffness_n_m",
    "reed.damping_ratio",
    "reed.contraction",
    "reed.operating_blowing_pa",
    "tonehole.lengths",
    "tonehole.orifice_holes",
];
const INDEX_HEADER: &str = "fingering\twritten\tconcert\tregister\topen_holes\tpressure_pa\tpressure_rule\tsegments\ttone_holes\tfile";

type Lowered<T> = Result<T, String>;

/// The rows of a tab-separated file whose first line is exactly `schema`. A blank line is no row.
fn tsv_rows(text: &str, origin: &str, schema: &str) -> Lowered<Vec<Vec<String>>> {
    let rows: Vec<Vec<String>> = text
        .lines()
        .map(|line| {
            if line.is_empty() {
                Vec::new()
            } else {
                line.split('\t').map(str::to_owned).collect()
            }
        })
        .collect();
    if rows.first().map(|row| row.len() == 1 && row[0] == schema) != Some(true) {
        return Err(format!("{origin}: first line must be {schema}"));
    }
    if let Some(field) = rows.iter().flatten().find(|field| field.starts_with('"')) {
        return Err(format!(
            "{origin}: quoted field {field:?}; the lowerer reads unquoted tab-separated text"
        ));
    }
    Ok(rows)
}

fn read_text(path: &Path) -> Lowered<String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// A specimen or chart table: the header row names each later row's fields.
fn table(path: &Path, schema: &str) -> Lowered<Vec<BTreeMap<String, String>>> {
    let origin = path.display().to_string();
    let rows = tsv_rows(&read_text(path)?, &origin, schema)?;
    let header = rows
        .get(1)
        .ok_or_else(|| format!("{origin}: no header row"))?;
    Ok(rows[2..]
        .iter()
        .filter(|row| !row.is_empty())
        .map(|row| header.iter().cloned().zip(row.iter().cloned()).collect())
        .collect())
}

fn field<'a>(row: &'a BTreeMap<String, String>, name: &str, origin: &str) -> Lowered<&'a str> {
    row.get(name)
        .map(String::as_str)
        .ok_or_else(|| format!("{origin}: a row has no {name} field"))
}

fn parse_f64(text: &str, what: &str) -> Lowered<f64> {
    text.parse::<f64>()
        .map_err(|_| format!("{what} is not a number: {text:?}"))
}

#[derive(Clone, Copy)]
enum UnitKind {
    Length,
    Area,
    Pressure,
    Frequency,
    Time,
    Mass,
    Stiffness,
    Force,
    Temperature,
    StiffnessPerArea,
    MassPerArea,
    Rate,
    LayLoss,
    LayStiffness,
}

impl UnitKind {
    fn scale(self, unit: &str) -> Option<f64> {
        match self {
            Self::Length => match unit {
                "m" => Some(1.0),
                "cm" => Some(1e-2),
                "mm" => Some(1e-3),
                "um" => Some(1e-6),
                _ => None,
            },
            Self::Area => match unit {
                "m2" => Some(1.0),
                "cm2" => Some(1e-4),
                "mm2" => Some(1e-6),
                _ => None,
            },
            Self::Pressure => match unit {
                "Pa" => Some(1.0),
                "kPa" => Some(1e3),
                "bar" => Some(1e5),
                "cmH2O" => Some(CM_H2O_PA),
                _ => None,
            },
            Self::Frequency => match unit {
                "Hz" => Some(1.0),
                "kHz" => Some(1e3),
                _ => None,
            },
            Self::Time => match unit {
                "s" => Some(1.0),
                "ms" => Some(1e-3),
                "us" => Some(1e-6),
                _ => None,
            },
            Self::Mass => match unit {
                "kg" => Some(1.0),
                "g" => Some(1e-3),
                "mg" => Some(1e-6),
                _ => None,
            },
            Self::Stiffness => match unit {
                "N/m" => Some(1.0),
                "kN/m" => Some(1e3),
                _ => None,
            },
            Self::Force => match unit {
                "N" => Some(1.0),
                "mN" => Some(1e-3),
                _ => None,
            },
            Self::Temperature => (unit == "K").then_some(1.0),
            Self::StiffnessPerArea => match unit {
                "Pa/m" => Some(1.0),
                "kPa/m" => Some(1e3),
                _ => None,
            },
            Self::MassPerArea => match unit {
                "kg/m2" => Some(1.0),
                "g/m2" => Some(1e-3),
                _ => None,
            },
            Self::Rate => (unit == "1/s").then_some(1.0),
            Self::LayLoss => match unit {
                "s/m" => Some(1.0),
                "ms/m" => Some(1e-3),
                _ => None,
            },
            Self::LayStiffness => {
                let exp = unit.strip_prefix("N/m^")?;
                if exp == "a" || exp.parse::<f64>().is_ok_and(f64::is_finite) {
                    Some(1.0)
                } else {
                    None
                }
            }
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Length => "length (m, cm, mm, um)",
            Self::Area => "area (m2, cm2, mm2)",
            Self::Pressure => "pressure (Pa, kPa, bar, cmH2O)",
            Self::Frequency => "frequency (Hz, kHz)",
            Self::Time => "time (s, ms, us)",
            Self::Mass => "mass (kg, g, mg)",
            Self::Stiffness => "stiffness (N/m, kN/m)",
            Self::Force => "force (N, mN)",
            Self::Temperature => "temperature (K)",
            Self::StiffnessPerArea => "stiffness per area (Pa/m, kPa/m)",
            Self::MassPerArea => "mass per area (kg/m2, g/m2)",
            Self::Rate => "damping rate (1/s)",
            Self::LayLoss => "lay loss (s/m, ms/m)",
            Self::LayStiffness => "lay stiffness (N/m^<alpha>)",
        }
    }
}

/// The description's keys and units; a later row with the same key replaces an earlier one.
pub(super) struct Description {
    keys: BTreeMap<String, String>,
    units: BTreeMap<String, String>,
}

impl Description {
    pub(super) fn parse(text: &str, origin: &str) -> Lowered<Self> {
        let rows = tsv_rows(text, origin, DESCRIPTION_SCHEMA)?;
        let mut keys = BTreeMap::new();
        let mut units = BTreeMap::new();
        for row in rows.iter().skip(2).filter(|row| !row.is_empty()) {
            let value = row
                .get(1)
                .ok_or_else(|| format!("{origin}: key {} has no value column", row[0]))?;
            keys.insert(row[0].clone(), value.clone());
            if let Some(unit) = row.get(2) {
                units.insert(row[0].clone(), unit.clone());
            } else {
                units.remove(&row[0]);
            }
        }
        Ok(Self { keys, units })
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.keys.get(key).map(String::as_str)
    }

    fn unit(&self, key: &str) -> Option<&str> {
        self.units.get(key).map(String::as_str)
    }

    fn has(&self, key: &str) -> bool {
        self.keys.contains_key(key)
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        self.keys.keys().any(|key| key.starts_with(prefix))
    }

    fn need(&self, key: &str) -> Lowered<&str> {
        match self.get(key) {
            None | Some("") => Err(format!("description is missing {key}")),
            Some("UNKNOWN") => Err(format!(
                "description key {key} is UNKNOWN and cannot be lowered"
            )),
            Some(value) => Ok(value),
        }
    }

    /// Validate `key`'s unit column against `expected` and convert to canonical SI.
    /// Canonical SI values return the authored token verbatim so floating-point
    /// spelling stays byte-identical to committed cards.
    fn si_str(&self, key: &str, expected: UnitKind) -> Lowered<String> {
        let raw = self.need(key)?;
        let unit = self.unit(key).ok_or_else(|| {
            format!(
                "description key {key} is missing unit column (expected {})",
                expected.label()
            )
        })?;
        let scale = expected.scale(unit).ok_or_else(|| {
            format!(
                "description key {key} has unit {unit:?}; expected {}",
                expected.label()
            )
        })?;
        let val = parse_f64(raw, key)?;
        if !val.is_finite() {
            return Err(format!("{key} is not finite: {raw:?}"));
        }
        if scale == 1.0 {
            Ok(raw.to_owned())
        } else {
            let scaled = val * scale;
            if !scaled.is_finite() {
                return Err(format!("{key} overflows SI conversion: {raw:?} {unit}"));
            }
            Ok(num(scaled))
        }
    }

    fn si_number(&self, key: &str, expected: UnitKind) -> Lowered<f64> {
        let raw = self.need(key)?;
        let unit = self.unit(key).ok_or_else(|| {
            format!(
                "description key {key} is missing unit column (expected {})",
                expected.label()
            )
        })?;
        let scale = expected.scale(unit).ok_or_else(|| {
            format!(
                "description key {key} has unit {unit:?}; expected {}",
                expected.label()
            )
        })?;
        let val = parse_f64(raw, key)?;
        let scaled = val * scale;
        if !scaled.is_finite() {
            return Err(format!("{key} is not finite: {raw:?} {unit}"));
        }
        Ok(scaled)
    }

    /// An optional row's value for one fingering: `at.<fingering>.<key>` replaces KEY, `-` means no row.
    fn option(&self, key: &str, fingering: &str) -> Lowered<Option<&str>> {
        let override_key = format!("at.{fingering}.{key}");
        let value = self.get(&override_key).or_else(|| self.get(key));
        match value {
            None | Some("-") => Ok(None),
            Some("") | Some("UNKNOWN") => Err(format!(
                "description key {key} is empty or UNKNOWN and cannot be lowered"
            )),
            Some(value) => Ok(Some(value)),
        }
    }

    /// Same as [`Self::option`], also validating and converting its declared unit column.
    fn option_si(&self, key: &str, fingering: &str, expected: UnitKind) -> Lowered<Option<String>> {
        let override_key = format!("at.{fingering}.{key}");
        let active_key = if self.has(&override_key) {
            override_key.as_str()
        } else if self.has(key) {
            key
        } else {
            return Ok(None);
        };
        match self.get(active_key) {
            None | Some("-") => Ok(None),
            Some("") | Some("UNKNOWN") => Err(format!(
                "description key {key} is empty or UNKNOWN and cannot be lowered"
            )),
            Some(_) => self.si_str(active_key, expected).map(Some),
        }
    }

    /// A required row's value for one fingering: `at.<fingering>.<key>` replaces KEY; `-` refuses.
    fn required_str(&self, key: &str, fingering: &str) -> Lowered<&str> {
        let override_key = format!("at.{fingering}.{key}");
        if self.has(&override_key) {
            match self.get(&override_key) {
                None | Some("") | Some("-") | Some("UNKNOWN") => Err(format!(
                    "description key {override_key} is empty, '-', or UNKNOWN and cannot be lowered"
                )),
                Some(value) => Ok(value),
            }
        } else {
            self.need(key)
        }
    }

    /// Same as [`Self::required_str`], validating and converting its declared unit column.
    fn required_si_str(&self, key: &str, fingering: &str, expected: UnitKind) -> Lowered<String> {
        let override_key = format!("at.{fingering}.{key}");
        if self.has(&override_key) {
            match self.get(&override_key) {
                None | Some("") | Some("-") | Some("UNKNOWN") => Err(format!(
                    "description key {override_key} is empty, '-', or UNKNOWN and cannot be lowered"
                )),
                Some(_) => self.si_str(&override_key, expected),
            }
        } else {
            self.si_str(key, expected)
        }
    }

    /// An explicit per-fingering numeric override (`at.<fingering>.<key>`), or `None` if absent/`-`.
    fn override_si_number(
        &self,
        key: &str,
        fingering: &str,
        expected: UnitKind,
    ) -> Lowered<Option<f64>> {
        let override_key = format!("at.{fingering}.{key}");
        match self.get(&override_key) {
            None | Some("-") => Ok(None),
            Some("") | Some("UNKNOWN") => Err(format!(
                "description key {override_key} is empty or UNKNOWN and cannot be lowered"
            )),
            Some(_) => self.si_number(&override_key, expected).map(Some),
        }
    }
}

/// Resolve description-borne environment gas declarations (`environment.gas_record`,
/// `environment.gas_component.<species>`, `environment.gas_water`, `environment.gas_phase`)
/// into the same validated [`super::thermochemical::Options`] accepted from CLI flags.
pub(super) fn description_gas_options(
    desc: &Description,
    root: &Path,
) -> Lowered<Option<super::thermochemical::Options>> {
    if !desc.has_prefix("environment.gas_") {
        return Ok(None);
    }
    let mut record = None;
    let mut components = Vec::new();
    let mut water = None;
    let mut phase = None;
    for key in desc.keys.keys() {
        let Some(suffix) = key.strip_prefix("environment.gas_") else {
            continue;
        };
        let value = desc.need(key)?;
        if value == "-" {
            continue;
        }
        if suffix == "record" {
            record = Some(root.join(value));
        } else if suffix == "water" {
            water = Some(if value == "none" {
                None
            } else {
                Some(SpeciesId::new(value).map_err(|e| format!("environment.gas_water: {e}"))?)
            });
        } else if suffix == "phase" {
            phase = Some(match value {
                "frozen" => ThermochemicalPhase::FrozenGas,
                "liquid-water" => ThermochemicalPhase::LiquidWaterLimit,
                _ => {
                    return Err(format!(
                        "environment.gas_phase must be 'frozen' or 'liquid-water', got {value:?}"
                    ));
                }
            });
        } else if let Some(species) = suffix.strip_prefix("component.") {
            if species.is_empty() {
                return Err(format!(
                    "{key} must name a species after environment.gas_component."
                ));
            }
            let parts: Vec<&str> = value.split_whitespace().collect();
            if parts.len() != 3 {
                return Err(format!(
                    "{key} must list 3 pack paths (SPECIES NASA9 TRANSPORT), got {}",
                    parts.len()
                ));
            }
            components.push([
                root.join(parts[0]),
                root.join(parts[1]),
                root.join(parts[2]),
            ]);
        } else {
            return Err(format!(
                "unknown gas environment key {key}; expected environment.gas_record, environment.gas_component.<species>, environment.gas_water or environment.gas_phase"
            ));
        }
    }
    let opts = super::thermochemical::Options::from_parts(record, components, water, phase)?;
    if opts.has_any_gas_flags() {
        Ok(Some(opts))
    } else {
        Ok(None)
    }
}

fn midi(name: &str) -> Lowered<i32> {
    let mut chars = name.chars();
    let pitch = match chars.next() {
        Some('C') => 0,
        Some('D') => 2,
        Some('E') => 4,
        Some('F') => 5,
        Some('G') => 7,
        Some('A') => 9,
        Some('B') => 11,
        _ => {
            return Err(format!(
                "note name {name:?} does not start with a letter A to G"
            ));
        }
    };
    let mut rest = chars.as_str();
    let mut shift = 0;
    while let Some(sign) = rest.chars().next().filter(|c| *c == '#' || *c == 'b') {
        shift += if sign == '#' { 1 } else { -1 };
        rest = &rest[1..];
    }
    let octave: i32 = rest
        .parse()
        .map_err(|_| format!("note name {name:?} has no octave number"))?;
    Ok(12 * (octave + 1) + pitch + shift)
}

fn uiowa_name(value: i32) -> String {
    format!(
        "{}{}",
        FLAT_NAME[value.rem_euclid(12) as usize],
        value.div_euclid(12) - 1
    )
}

/// Plain decimal with at most 10 places, no exponent; "0" for zero and for a rounded "-0".
fn num(value: f64) -> String {
    let text = format!("{value:.10}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text.is_empty() || text == "-0" {
        "0".into()
    } else {
        text.into()
    }
}

/// Shortest round-trip digits in the LowerExp spelling (3.7e3, 2e-2, 0e0).
fn exp(value: f64) -> String {
    if value == 0.0 {
        "0e0".into()
    } else {
        format!("{value:e}")
    }
}

/// Python's `repr` of a float: shortest round-trip digits, fixed for decimal exponents -4 to 15,
/// otherwise `d.ddde-06` with a sign and at least two exponent digits.
fn py_repr(value: f64) -> Lowered<String> {
    if !value.is_finite() {
        return Err(format!("reed value {value} is not finite"));
    }
    if value == 0.0 {
        return Ok(if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .into());
    }
    let sci = format!("{:e}", value.abs());
    let (mantissa, exponent) = sci.split_once('e').ok_or("LowerExp has no exponent")?;
    let exponent: i32 = exponent
        .parse()
        .map_err(|_| "LowerExp exponent is not an integer")?;
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let body = if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let whole = exponent as usize + 1;
            if digits.len() <= whole {
                format!("{digits}{}.0", "0".repeat(whole - digits.len()))
            } else {
                format!("{}.{}", &digits[..whole], &digits[whole..])
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        }
    } else {
        format!(
            "{mantissa}e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    };
    Ok(format!("{}{body}", if value < 0.0 { "-" } else { "" }))
}

/// Python's `round(value, 10)`: the double nearest the value rounded to ten decimals.
fn round10(value: f64) -> f64 {
    format!("{value:.10}").parse().unwrap_or(value)
}

type Dimensions = BTreeMap<(String, String), BTreeMap<String, f64>>;

fn dimensions(specimen: &Path) -> Lowered<Dimensions> {
    let path = specimen.join("dimensions.tsv");
    let origin = path.display().to_string();
    let mut found = Dimensions::new();
    for row in table(&path, "frankensim.specimen-dimensions.v1")? {
        let key = (
            field(&row, "part", &origin)?.to_owned(),
            field(&row, "feature", &origin)?.to_owned(),
        );
        let name = field(&row, "quantity", &origin)?;
        if matches!(
            name,
            "axial-position"
                | "diameter"
                | "hole-diameter"
                | "min-diameter"
                | "chimney-height"
                | "hole-length-shortest"
        ) && field(&row, "unit", &origin)? != "m"
        {
            return Err(format!("{origin}: {} {name} must be in metres", key.1));
        }
        let value = parse_f64(
            field(&row, "value_si", &origin)?,
            &format!("{origin} {} {}", key.0, key.1),
        )?;
        if !value.is_finite() {
            return Err(format!(
                "{origin}: {} {} {name} is not finite",
                key.0, key.1
            ));
        }
        let values = found.entry(key.clone()).or_default();
        if values.insert(name.to_owned(), value).is_some() {
            return Err(format!("{origin}: duplicate {} {} {name}", key.0, key.1));
        }
    }
    Ok(found)
}

fn quantity(q: &BTreeMap<String, f64>, name: &str, what: &str) -> Lowered<f64> {
    q.get(name)
        .copied()
        .ok_or_else(|| format!("{what} is missing {name}"))
}

fn bore_knots(dims: &Dimensions) -> Lowered<Vec<(f64, f64)>> {
    let mut stations = Vec::new();
    for ((part, feature), q) in dims {
        if part == "bore" && feature.starts_with("station-") {
            stations.push((
                quantity(q, "axial-position", feature)?,
                quantity(q, "diameter", feature)? / 2.0,
            ));
        }
        // A diameter printed at a hole ("at-hole-NN") takes its position from that hole.
        if part == "bore" && feature.starts_with("at-hole-") {
            let hole = &feature[3..];
            let position = dims
                .get(&("tone-holes".to_owned(), hole.to_owned()))
                .ok_or_else(|| {
                    format!("{feature} names {hole}, which the specimen does not print")
                })?;
            stations.push((
                quantity(position, "axial-position", hole)?,
                quantity(q, "diameter", feature)? / 2.0,
            ));
        }
    }
    stations.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    stations.dedup();
    if let Some(pair) = stations.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(format!("conflicting bore radii at {} m", pair[0].0));
    }
    if stations.len() < 2 {
        return Err("specimen has fewer than two bore stations".into());
    }
    Ok(stations)
}

fn hole_number(feature: &str) -> Lowered<i64> {
    feature[5..]
        .parse()
        .map_err(|_| format!("{feature} is not hole-NN"))
}

/// Each hole's position, height and radius; omitted holes stay out unless the fingering opens them.
fn holes_of(
    desc: &Description,
    dims: &Dimensions,
    open: &BTreeSet<i64>,
) -> Lowered<BTreeMap<i64, (f64, f64, f64)>> {
    let height = desc
        .get("tonehole.height_quantity")
        .unwrap_or("chimney-height");
    let diameter = desc
        .get("tonehole.diameter_quantity")
        .unwrap_or("min-diameter");
    let mut omitted = BTreeSet::new();
    for hole in desc
        .get("tonehole.omit")
        .unwrap_or("")
        .split(',')
        .filter(|h| !h.is_empty())
    {
        omitted.insert(
            hole.parse::<i64>()
                .map_err(|_| format!("tonehole.omit lists {hole:?}, not a hole number"))?,
        );
    }
    let mut holes = BTreeMap::new();
    for ((part, feature), q) in dims {
        if part != "tone-holes" || !feature.starts_with("hole-") {
            continue;
        }
        let number = hole_number(feature)?;
        if omitted.contains(&number) && !open.contains(&number) {
            continue;
        }
        let mut q = q.clone();
        if omitted.contains(&number) && !q.contains_key(height) {
            if desc.has("tonehole.height_unprinted_m") {
                q.insert(
                    height.to_owned(),
                    desc.si_number("tonehole.height_unprinted_m", UnitKind::Length)?,
                );
            }
        }
        let position = quantity(&q, "axial-position", feature)?;
        let hole_height = quantity(&q, height, feature)?;
        let hole_diameter = quantity(&q, diameter, feature)?;
        holes.insert(number, (position, hole_height, hole_diameter / 2.0));
    }
    Ok(holes)
}

fn radius_at(knots: &[(f64, f64)], x: f64) -> Lowered<f64> {
    for pair in knots.windows(2) {
        let ((xa, ra), (xb, rb)) = (pair[0], pair[1]);
        if xa <= x && x <= xb {
            return Ok(ra + (rb - ra) * (x - xa) / (xb - xa));
        }
    }
    Err(format!("position {x} m lies outside the bore stations"))
}

fn mouthpiece_segments(desc: &Description, dims: &Dimensions) -> Lowered<Vec<Segment>> {
    let part = desc.need("mouthpiece.part")?;
    if part == "-" {
        // A double reed has no mouthpiece: the bore stations start at the reed tip.
        if desc.has("mouthpiece.barrel_pull_m") {
            return Err("mouthpiece.barrel_pull_m needs a mouthpiece".into());
        }
        return Ok(Vec::new());
    }
    let features = desc.need("mouthpiece.exit_cone_features")?;
    let (near_name, exit_name) = features
        .split_once(',')
        .filter(|(_, exit)| !exit.contains(','))
        .ok_or("mouthpiece.exit_cone_features needs two features separated by one comma")?;
    let volume_feature = desc.need("mouthpiece.volume_feature")?;
    let feature = |name: &str| {
        dims.get(&(part.to_owned(), name.to_owned()))
            .ok_or_else(|| format!("specimen has no {part} {name} row"))
    };
    let (near, exit, volume) = (
        feature(near_name)?,
        feature(exit_name)?,
        feature(volume_feature)?,
    );
    let cone_length =
        quantity(exit, "axial-position", exit_name)? - quantity(near, "axial-position", near_name)?;
    let r_in = quantity(near, "diameter", near_name)? / 2.0;
    let r_out = quantity(exit, "diameter", exit_name)? / 2.0;
    let cone_volume =
        std::f64::consts::PI / 3.0 * cone_length * (r_in * r_in + r_in * r_out + r_out * r_out);
    let interior_length = quantity(volume, "total-length", volume_feature)? - cone_length;
    let interior_volume = quantity(volume, "internal-volume", volume_feature)? - cone_volume;
    if interior_length <= 0.0 || interior_volume <= 0.0 {
        return Err("mouthpiece total length or volume does not exceed its exit cone".into());
    }
    let l_eq = interior_volume / (std::f64::consts::PI * (r_in * r_in));
    let mut segments = vec![
        Segment::Cylinder {
            radius: round10(r_in),
            length: round10(l_eq),
        },
        Segment::Cone {
            inlet_radius: round10(r_in),
            outlet_radius: round10(r_out),
            length: round10(cone_length),
        },
    ];
    if desc.has("mouthpiece.barrel_pull_m") {
        // The gap a pulled barrel opens, at the mouthpiece's exit radius.
        let pull = desc.si_str("mouthpiece.barrel_pull_m", UnitKind::Length)?;
        segments.push(Segment::Cylinder {
            radius: round10(r_out),
            length: parse_f64(&pull, "mouthpiece.barrel_pull_m")?,
        });
    }
    Ok(segments)
}

fn axial_segment(xa: f64, ra: f64, xb: f64, rb: f64) -> Lowered<Segment> {
    let length = xb - xa;
    if length <= 0.0 {
        return Err(format!("non-positive axial length between {xa} and {xb}"));
    }
    Ok(if (ra - rb).abs() <= 1e-12 {
        Segment::Cylinder {
            radius: round10(ra),
            length: round10(length),
        }
    } else {
        Segment::Cone {
            inlet_radius: round10(ra),
            outlet_radius: round10(rb),
            length: round10(length),
        }
    })
}

/// Split at every station and chimney. Round once to the performance card's
/// precision so the passive path sees exactly the geometry sent to the reed.
fn instrument_duct(desc: &Description, dims: &Dimensions, open: &BTreeSet<i64>) -> Lowered<Duct> {
    let knots = bore_knots(dims)?;
    let holes = holes_of(desc, dims, open)?;
    for number in open {
        if !holes.contains_key(number) {
            return Err(format!(
                "fingering opens hole {number} absent from the specimen"
            ));
        }
    }
    // Points in insertion order, as the Python lowerer's dict: a hole joins the first point within 1 nm.
    let mut points: Vec<(f64, f64, Vec<(i64, f64, f64)>)> =
        knots.iter().map(|&(x, r)| (x, r, Vec::new())).collect();
    for (&number, &(x, height, radius)) in &holes {
        let at = match points.iter().position(|point| (point.0 - x).abs() < 1e-9) {
            Some(at) => at,
            None => {
                points.push((x, radius_at(&knots, x)?, Vec::new()));
                points.len() - 1
            }
        };
        points[at].2.push((number, height, radius));
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut segments = mouthpiece_segments(desc, dims)?;
    for (index, (x, bore_radius, here)) in points.iter().enumerate() {
        for &(number, height, radius) in here {
            if radius >= *bore_radius {
                return Err(format!(
                    "hole-{number:02} radius {radius} is not below its bore radius {bore_radius}"
                ));
            }
            segments.push(Segment::ToneHole {
                hole_radius: round10(radius),
                chimney_height: round10(height),
                bore_radius: round10(*bore_radius),
                state: if open.contains(&number) {
                    HoleState::Open
                } else {
                    HoleState::Closed
                },
            });
        }
        if let Some((next_x, next_r, _)) = points.get(index + 1) {
            segments.push(axial_segment(*x, *bore_radius, *next_x, *next_r)?);
        }
    }
    for (i, segment) in segments.iter().enumerate() {
        segment
            .validate()
            .map_err(|e| format!("segment {i}: {e}"))?;
    }
    Ok(Duct { segments })
}

fn duct_records(desc: &Description, duct: &Duct) -> Lowered<Vec<String>> {
    let mut records = Vec::with_capacity(duct.segments.len());
    for (i, segment) in duct.segments.iter().enumerate() {
        records.push(match *segment {
            Segment::Cylinder { radius, length } => {
                // The optional third mouthpiece segment preserves the author's SI spelling.
                let length = if i == 2 && desc.has("mouthpiece.barrel_pull_m") {
                    desc.si_str("mouthpiece.barrel_pull_m", UnitKind::Length)?
                } else {
                    num(length)
                };
                format!("cylinder {} {length}", num(radius))
            }
            Segment::Cone {
                inlet_radius,
                outlet_radius,
                length,
            } => {
                format!(
                    "cone {} {} {}",
                    num(inlet_radius),
                    num(outlet_radius),
                    num(length)
                )
            }
            Segment::ToneHole {
                hole_radius,
                chimney_height,
                bore_radius,
                state,
            } => {
                let sigma = match state {
                    HoleState::Open => 1,
                    HoleState::Closed => 0,
                    HoleState::Vent(_) => return Err("expected a binary fingering".into()),
                };
                format!(
                    "hole {} {} {} {sigma}",
                    num(hole_radius),
                    num(chimney_height),
                    num(bore_radius)
                )
            }
            Segment::Profile { .. } => return Err("expected a station bore".into()),
        });
    }
    Ok(records)
}

fn pressure_curve(desc: &Description, root: &Path) -> Lowered<Option<Vec<(i32, f64)>>> {
    let table_rel = desc.need("player.pressure_table")?;
    if table_rel == "-" {
        return Ok(None);
    }
    let group = desc.need("player.instrument_group")?;
    let level = desc.need("player.level")?;
    let path = root.join(table_rel);
    let origin = path.display().to_string();
    let mut sums: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
    for row in table(&path, "frankensim.player-blowing-pressure.v1")? {
        if field(&row, "instrument", &origin)? == group && field(&row, "level", &origin)? == level {
            let pressure = parse_f64(
                field(&row, "mean_cm_h2o", &origin)?,
                &format!("{origin} mean_cm_h2o"),
            )?;
            sums.entry(midi(field(&row, "pitch", &origin)?)?)
                .or_default()
                .push(pressure);
        }
    }
    if sums.is_empty() {
        return Err(format!("no {level} rows for {group} in {origin}"));
    }
    Ok(Some(
        sums.into_iter()
            .map(|(note, values)| {
                (
                    note,
                    values.iter().fold(0.0, |sum, v| sum + v) / values.len() as f64 * CM_H2O_PA,
                )
            })
            .collect(),
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CardFormat {
    V1,
    V2,
}

fn pressure_for(
    desc: &Description,
    curve: Option<&[(i32, f64)]>,
    note: i32,
    reach: i32,
    step: f64,
    fingering: &str,
) -> Lowered<(f64, &'static str)> {
    if let Some(value) =
        desc.override_si_number("reed.operating_blowing_pa", fingering, UnitKind::Pressure)?
    {
        return Ok(((value / step).round_ties_even() * step, "per-note-override"));
    }
    let Some(curve) = curve else {
        let value = desc.si_number("reed.operating_blowing_pa", UnitKind::Pressure)?;
        return Ok((
            (value / step).round_ties_even() * step,
            "fixed-operating-point",
        ));
    };
    let (lo, hi) = (curve[0].0, curve[curve.len() - 1].0);
    if note < lo - reach || note > hi + reach {
        return Err(format!(
            "{} lies more than {reach} semitones outside the published pressure range",
            uiowa_name(note)
        ));
    }
    let (value, rule) = if note <= lo {
        (
            curve[0].1,
            if note < lo {
                "held-nearest"
            } else {
                "tabulated"
            },
        )
    } else if note >= hi {
        (
            curve[curve.len() - 1].1,
            if note > hi {
                "held-nearest"
            } else {
                "tabulated"
            },
        )
    } else {
        // The last window that holds the note decides, as in the Python lowerer.
        let mut found = (f64::NAN, "interpolated");
        for pair in curve.windows(2) {
            let ((ma, pa), (mb, pb)) = (pair[0], pair[1]);
            if ma <= note && note <= mb {
                let value = pa + (pb - pa) * f64::from(note - ma) / f64::from(mb - ma);
                found = (
                    value,
                    if note == ma || note == mb {
                        "tabulated"
                    } else {
                        "interpolated"
                    },
                );
            }
        }
        found
    };
    Ok(((value / step).round_ties_even() * step, rule))
}

fn gesture(desc: &Description, pressure: f64) -> Lowered<String> {
    let attack = desc.si_number("gesture.attack_s", UnitKind::Time)?;
    let mut start = desc.si_number("gesture.attack_start_s", UnitKind::Time)?;
    if desc.has("tongue.contact_duration_s") {
        start = round10(start - desc.si_number("tongue.contact_duration_s", UnitKind::Time)?);
        if start < 0.0 {
            return Err("tongue.contact_duration_s exceeds gesture.attack_start_s".into());
        }
    }
    let release_at = desc.si_number("gesture.release_start_s", UnitKind::Time)?;
    let release = desc.si_number("gesture.release_s", UnitKind::Time)?;
    let control_rate = desc.si_str("gesture.control_rate_hz", UnitKind::Frequency)?;
    Ok(format!(
        "frankensim-gesture-schedule-v1\ncontrol_rate_hz\t{control_rate}\n\
         tracks\t1\ntrack\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t2\n\
         event\t{}\t{}\tpressure-pa\t{}\nevent\t{}\t{}\tpressure-pa\t0e0\n",
        exp(start),
        exp(attack),
        exp(pressure),
        exp(release_at),
        exp(release),
    ))
}

fn tongue_fields(desc: &Description) -> Lowered<Option<[String; 5]>> {
    if !desc.has("tongue.contact_area_m2") {
        return Ok(None);
    }
    let area_t = desc.si_number("tongue.contact_area_m2", UnitKind::Area)?;
    let area_r = desc.si_number("reed.effective_area_m2", UnitKind::Area)?;
    let force_n = desc.si_number("tongue.contact_force_n", UnitKind::Force)?;
    let release_start = desc.si_number("gesture.attack_start_s", UnitKind::Time)?;
    let contact_duration = desc.si_number("tongue.contact_duration_s", UnitKind::Time)?;
    let unload_start = round10(release_start - contact_duration);
    let unload_s = desc.si_number("gesture.attack_s", UnitKind::Time)?;
    let release_s = desc.si_number("tongue.release_s", UnitKind::Time)?;
    if unload_start < 0.0 || unload_start + unload_s > release_start {
        return Err(
            "tongue contact window does not enclose the pre-release mouth-pressure ramp".into(),
        );
    }
    Ok(Some([
        num(area_t),
        num(area_r),
        num(force_n),
        num(release_start),
        num(release_s),
    ]))
}

fn tongue_record(desc: &Description, format: CardFormat) -> Lowered<String> {
    let Some([area_t, area_r, force_n, release_start, release_s]) = tongue_fields(desc)? else {
        return Ok(String::new());
    };
    Ok(match format {
        CardFormat::V1 => {
            format!("tongue_contact {area_t} {area_r} {force_n} {release_start} {release_s}\n")
        }
        CardFormat::V2 => format!(
            "tongue_contact contact_area={area_t}m2 reed_area={area_r}m2 force={force_n}N release_start={release_start}s release_duration={release_s}s\n"
        ),
    })
}

/// The `reed` values: literal mechanical parameters, or the per-area set of Chatziioannou and van
/// Walstijn (closing pressure K_a h0, mass m_a S_r, stiffness K_a S_r, damping g / (2 sqrt(K_a/m_a))).
fn reed_six(desc: &Description, fingering: &str) -> Lowered<[String; 6]> {
    let height = desc.required_si_str("reed.rest_opening_m", fingering, UnitKind::Length)?;
    let width = desc.required_si_str("reed.width_m", fingering, UnitKind::Length)?;
    if !desc.has("reed.stiffness_per_area_pa_m") {
        return Ok([
            height,
            width,
            desc.required_si_str("reed.closing_pressure_pa", fingering, UnitKind::Pressure)?,
            desc.required_si_str("reed.mass_kg", fingering, UnitKind::Mass)?,
            desc.required_si_str("reed.stiffness_n_m", fingering, UnitKind::Stiffness)?,
            desc.required_str("reed.damping_ratio", fingering)?
                .to_owned(),
        ]);
    }
    let h0 = parse_f64(&height, "reed.rest_opening_m")?;
    for literal_key in [
        "reed.closing_pressure_pa",
        "reed.mass_kg",
        "reed.stiffness_n_m",
        "reed.damping_ratio",
    ] {
        let override_key = format!("at.{fingering}.{literal_key}");
        if desc.has(&override_key) {
            return Err(format!(
                "{override_key} cannot be combined with per-area reed mode (reed.stiffness_per_area_pa_m)"
            ));
        }
    }
    let area = desc.si_number("reed.effective_area_m2", UnitKind::Area)?;
    let k_a = desc.si_number("reed.stiffness_per_area_pa_m", UnitKind::StiffnessPerArea)?;
    let m_a = desc.si_number("reed.mass_per_area_kg_m2", UnitKind::MassPerArea)?;
    let g = desc.si_number("reed.damping_rate_1_s", UnitKind::Rate)?;
    let closing = k_a * h0;
    if desc.has("reed.tip_opening_cap_m") {
        let cap = desc.si_number("reed.tip_opening_cap_m", UnitKind::Length)?;
        if h0 > cap {
            return Err(format!(
                "equilibrium reed opening {} m exceeds tip opening cap {} m",
                py_repr(h0)?,
                desc.need("reed.tip_opening_cap_m")?
            ));
        }
    }
    let stiffness = k_a * area;
    let mass = m_a * area;
    let zeta = g / (2.0 * (k_a / m_a).sqrt());
    Ok([
        num(h0),
        width,
        num(closing),
        py_repr(mass)?,
        py_repr(stiffness)?,
        py_repr(zeta)?,
    ])
}

fn reed_record(desc: &Description, fingering: &str, format: CardFormat) -> Lowered<String> {
    let [h0, width, closing, mass, stiffness, zeta] = reed_six(desc, fingering)?;
    let lay = if let Some(lay_k) =
        desc.option_si("reed.lay_stiffness", fingering, UnitKind::LayStiffness)?
    {
        let lay_unit = desc
            .unit(&format!("at.{fingering}.reed.lay_stiffness"))
            .or_else(|| desc.unit("reed.lay_stiffness"))
            .unwrap_or("N/m^a");
        let exp_s = desc.need("reed.lay_exponent")?.to_owned();
        let onset = desc.si_str("reed.lay_onset_m", UnitKind::Length)?;
        let loss = desc.si_str("reed.lay_loss_s_per_m", UnitKind::LayLoss)?;
        Some((lay_k, lay_unit.to_owned(), exp_s, onset, loss))
    } else {
        None
    };
    Ok(match format {
        CardFormat::V1 => {
            let mut row = format!("{h0} {width} {closing} {mass} {stiffness} {zeta}");
            if let Some((lay_k, _, exp_s, onset, loss)) = lay {
                row.push_str(&format!(" {lay_k} {exp_s} {onset} {loss}"));
            }
            row
        }
        CardFormat::V2 => {
            let mut row = format!(
                "rest_opening={h0}m width={width}m closing_pressure={closing}Pa mass={mass}kg stiffness={stiffness}N/m damping_ratio={zeta}"
            );
            if let Some((lay_k, lay_unit, exp_s, onset, loss)) = lay {
                row.push_str(&format!(
                    " lay_stiffness={lay_k}{lay_unit} lay_exponent={exp_s} lay_onset={onset}m lay_loss={loss}s/m"
                ));
            }
            row
        }
    })
}

/// One gas declaration as written: a pack (its manifest must exist), a mixture, or T, p and RH.
fn gas_record(
    desc: &Description,
    prefix: &str,
    root: &Path,
    format: CardFormat,
) -> Lowered<String> {
    let pack_key = format!("{prefix}.gas_pack");
    if desc.has(&pack_key) {
        let pack = desc.need(&pack_key)?;
        let manifest = root
            .join("data/matdb/seed-v1")
            .join(pack)
            .join("manifest.tsv");
        if !manifest.is_file() {
            return Err(format!(
                "missing gas pack manifest data/matdb/seed-v1/{pack}/manifest.tsv"
            ));
        }
        return Ok(match format {
            CardFormat::V1 => format!("pack {pack}"),
            CardFormat::V2 => format!("pack={pack}"),
        });
    }
    let temp = desc.si_str(&format!("{prefix}.temperature_k"), UnitKind::Temperature)?;
    let press = desc.si_str(&format!("{prefix}.pressure_pa"), UnitKind::Pressure)?;
    if desc.has(&format!("{prefix}.composition")) {
        let comp = desc.need(&format!("{prefix}.composition"))?;
        return Ok(match format {
            CardFormat::V1 => format!("mixture {temp} {press} {comp}"),
            CardFormat::V2 => {
                let words: Vec<&str> = comp.split_whitespace().collect();
                if words.len() < 4 {
                    return Err(format!(
                        "{prefix}.composition must start with '<basis> <count> <species> <fraction> ...'"
                    ));
                }
                let basis = words[0];
                let count: usize = words[1]
                    .parse()
                    .map_err(|_| format!("{prefix}.composition count is not an integer"))?;
                if words.len() != 2 + 2 * count {
                    return Err(format!(
                        "{prefix}.composition declares {count} species but has {} trailing tokens",
                        words.len() - 2
                    ));
                }
                let mut sp_names = Vec::with_capacity(count);
                let mut sp_kv = Vec::with_capacity(count);
                for pair in words[2..].chunks_exact(2) {
                    sp_names.push(pair[0]);
                    sp_kv.push(format!("{}={}", pair[0], pair[1]));
                }
                format!(
                    "temperature={temp}K pressure={press}Pa basis={basis} species={} {}",
                    sp_names.join(","),
                    sp_kv.join(" ")
                )
            }
        });
    }
    let rh = desc.need(&format!("{prefix}.relative_humidity"))?;
    Ok(match format {
        CardFormat::V1 => format!("{temp} {press} {rh}"),
        CardFormat::V2 => format!("temperature={temp}K pressure={press}Pa relative_humidity={rh}"),
    })
}

fn observer_row(desc: &Description, format: CardFormat) -> Lowered<String> {
    let has_record = desc.has("observer.record");
    let has_named = desc.has("observer.kind")
        || desc.has("observer.x_m")
        || desc.has("observer.y_m")
        || desc.has("observer.z_m")
        || desc.has("observer.distance_m");
    if has_record && has_named {
        return Err(
            "description cannot declare both positional observer.record and named observer.kind / observer.* coordinates".into(),
        );
    }
    if has_named {
        let kind = desc.need("observer.kind")?;
        return match kind {
            "baffled_outlet" => {
                let x = desc.si_str("observer.x_m", UnitKind::Length)?;
                let y = desc.si_str("observer.y_m", UnitKind::Length)?;
                let z = desc.si_str("observer.z_m", UnitKind::Length)?;
                let r = desc.need("observer.radial_rings")?;
                let a = desc.need("observer.angular_points")?;
                let f = desc.si_str("observer.band_top_hz", UnitKind::Frequency)?;
                Ok(match format {
                    CardFormat::V1 => format!("baffled_outlet {x} {y} {z} {r} {a} {f}"),
                    CardFormat::V2 => format!(
                        "baffled_outlet x={x}m y={y}m z={z}m radial_rings={r} angular_points={a} band_top={f}Hz"
                    ),
                })
            }
            "listener_m" | "listener" => {
                let d = desc.si_str("observer.distance_m", UnitKind::Length)?;
                Ok(match format {
                    CardFormat::V1 => format!("listener_m {d}"),
                    CardFormat::V2 => format!("listener distance={d}m"),
                })
            }
            other => Err(format!(
                "observer.kind must be 'baffled_outlet' or 'listener_m', got {other:?}"
            )),
        };
    }
    let raw = desc.need("observer.record")?;
    if format == CardFormat::V1 {
        return Ok(raw.to_owned());
    }
    let words: Vec<&str> = raw.split_whitespace().collect();
    match words.as_slice() {
        ["baffled_outlet", x, y, z, r, a, f] => Ok(format!(
            "baffled_outlet x={x}m y={y}m z={z}m radial_rings={r} angular_points={a} band_top={f}Hz"
        )),
        ["listener_m", d] => Ok(format!("listener distance={d}m")),
        _ => Err(format!(
            "observer.record {raw:?} cannot be lowered to named v2 parameters"
        )),
    }
}

fn compile_limits_row(desc: &Description, format: CardFormat) -> Lowered<String> {
    let has_pos = desc.has("compile_limits");
    let has_named = desc.has("compile.max_work") || desc.has("compile.max_controls");
    if has_pos && has_named {
        return Err(
            "description cannot declare both compile_limits and named compile.max_work / compile.max_controls".into(),
        );
    }
    let (work, controls) = if has_named {
        (
            desc.need("compile.max_work")?.to_owned(),
            desc.need("compile.max_controls")?.to_owned(),
        )
    } else {
        let raw = desc.need("compile_limits")?;
        let words: Vec<&str> = raw.split_whitespace().collect();
        let &[w, c] = words.as_slice() else {
            return Err(format!(
                "compile_limits must have MAX_WORK MAX_CONTROLS, got {raw:?}"
            ));
        };
        (w.to_owned(), c.to_owned())
    };
    Ok(match format {
        CardFormat::V1 => format!("compile_limits {work} {controls}"),
        CardFormat::V2 => format!("compile_limits max_work={work} max_controls={controls}"),
    })
}

fn segment_to_v2(row: &str) -> Lowered<String> {
    let words: Vec<&str> = row.split_whitespace().collect();
    match words.as_slice() {
        ["cylinder", r, l] => Ok(format!("cylinder radius={r}m length={l}m")),
        ["cone", r0, r1, l] => Ok(format!(
            "cone inlet_radius={r0}m outlet_radius={r1}m length={l}m"
        )),
        ["hole", hr, ch, br, op] => Ok(format!(
            "hole radius={hr}m chimney_height={ch}m bore_radius={br}m opening={op}"
        )),
        _ => Err(format!("unexpected lowered segment record {row:?}")),
    }
}

fn gas_field_rows(desc: &Description, format: CardFormat) -> Lowered<String> {
    if !desc.has("bore.gas_field_mode") {
        return Ok(String::new());
    }
    let species: Vec<&str> = desc
        .need("bore.gas_field_species")?
        .split_whitespace()
        .collect();
    let stations: Vec<&str> = desc
        .keys
        .iter()
        .filter(|(key, _)| key.starts_with("bore.gas_station."))
        .map(|(key, _)| desc.need(key))
        .collect::<Lowered<_>>()?;
    if stations.len() < 2 {
        return Err("bore.gas_field_mode needs at least two bore.gas_station.NN rows".into());
    }
    if let Some(short) = stations
        .iter()
        .find(|s| s.split_whitespace().count() != 2 + species.len())
    {
        return Err(format!(
            "gas station '{short}' needs X_M T_K and one fraction per species ({})",
            species.len()
        ));
    }
    let mode = desc.need("bore.gas_field_mode")?;
    let steps = desc.need("bore.gas_field_steps")?;
    let basis = desc.need("bore.gas_field_basis")?;
    let mut rows = match format {
        CardFormat::V1 => format!(
            "gas_field {mode} {steps} {} {basis} {} {}\n",
            stations.len(),
            species.len(),
            species.join(" ")
        ),
        CardFormat::V2 => format!(
            "gas_field mode={mode} steps={steps} stations={} basis={basis} species={}\n",
            stations.len(),
            species.join(",")
        ),
    };
    for station in stations {
        match format {
            CardFormat::V1 => rows.push_str(&format!("gas_station {station}\n")),
            CardFormat::V2 => {
                let toks: Vec<&str> = station.split_whitespace().collect();
                rows.push_str(&format!(
                    "gas_station x={}m temperature={}K",
                    toks[0], toks[1]
                ));
                for (sp, frac) in species.iter().zip(&toks[2..]) {
                    rows.push_str(&format!(" {sp}={frac}"));
                }
                rows.push('\n');
            }
        }
    }
    Ok(rows)
}

/// Keep the exact epsilon token for the two card formats, and bind the
/// same law for passive measurements without constructing a player.
fn hole_interaction(desc: &Description) -> Lowered<Option<(&str, OpenHoleInteraction)>> {
    if !desc.has("tonehole.interaction_law") && !desc.has("tonehole.interaction_epsilon") {
        return Ok(None);
    }
    if desc.need("tonehole.interaction_law")? != "tmmi" {
        return Err("tonehole.interaction_law must be tmmi".into());
    }
    let eps = desc.need("tonehole.interaction_epsilon")?;
    let words: Vec<_> = eps.split_whitespace().collect();
    let (token, piston) = match words.as_slice() {
        [value] => (*value, false),
        [value, "piston"] => (*value, true),
        _ => {
            return Err(format!(
                "tonehole.interaction_epsilon must be 'EPSILON [piston]', got {eps:?}"
            ));
        }
    };
    let law = OpenHoleInteraction::new(parse_f64(token, "tonehole.interaction_epsilon")?)
        .and_then(|law| if piston { law.with_piston() } else { Ok(law) })
        .map_err(|e| format!("tonehole.interaction_epsilon: {e}"))?;
    Ok(Some((token, law)))
}

fn hole_lengths(desc: &Description, fingering: &str) -> Lowered<Option<&'static str>> {
    match desc.option("tonehole.lengths", fingering)? {
        Some("lefebvre-scavone-2012") => Ok(Some("lefebvre-scavone-2012")),
        None => Ok(None),
        Some(other) => Err(format!("unsupported tonehole.lengths {other:?}")),
    }
}

/// The rows between the bore and compile_limits, in the order the reed parser reads them.
fn tail_rows(
    desc: &Description,
    records: &[String],
    fingering: &str,
    format: CardFormat,
) -> Lowered<String> {
    let mut rows = gas_field_rows(desc, format)?;
    if let Some((epsilon, law)) = hole_interaction(desc)? {
        let suffix = match (law.is_piston(), format) {
            (false, _) => "",
            (true, CardFormat::V1) => " piston",
            (true, CardFormat::V2) => " mutual=piston",
        };
        match format {
            CardFormat::V1 => {
                rows.push_str(&format!("open_hole_interaction tmmi {epsilon}{suffix}\n"))
            }
            CardFormat::V2 => rows.push_str(&format!(
                "open_hole_interaction law=tmmi epsilon={epsilon}{suffix}\n"
            )),
        }
    }
    if let Some(lengths) = hole_lengths(desc, fingering)? {
        match format {
            CardFormat::V1 => rows.push_str(&format!("tonehole_lengths {lengths}\n")),
            CardFormat::V2 => rows.push_str(&format!("tonehole_lengths law={lengths}\n")),
        }
    }
    if desc.has("reed.constriction_noise_seed") {
        let seed = desc.need("reed.constriction_noise_seed")?;
        let rad = desc.si_str("reed.constriction_noise_duct_radius_m", UnitKind::Length)?;
        match format {
            CardFormat::V1 => rows.push_str(&format!("constriction_noise {seed} {rad}\n")),
            CardFormat::V2 => rows.push_str(&format!(
                "constriction_noise seed={seed} duct_radius={rad}m\n"
            )),
        }
    }
    if let Some(orifice) = desc.option("tonehole.orifice_holes", fingering)? {
        if orifice != "open" {
            return Err(format!(
                "tonehole.orifice_holes is '{orifice}'; the lowerer takes 'open' (every open hole) or '-'"
            ));
        }
        let count = records
            .iter()
            .filter(|r| r.starts_with("hole ") && r.ends_with(" 1"))
            .count();
        if count == 0 {
            return Err(format!(
                "tonehole.orifice_holes open on fingering {fingering}, which opens no hole"
            ));
        }
        match format {
            CardFormat::V1 => rows.push_str(&format!("open_hole_orifice {count}\n")),
            CardFormat::V2 => rows.push_str(&format!("open_hole_orifice holes={count}\n")),
        }
    }
    if desc.has("line_ladder") {
        let raw = desc.need("line_ladder")?;
        let words: Vec<&str> = raw.split_whitespace().collect();
        let &[tol, taps] = words.as_slice() else {
            return Err(format!(
                "line_ladder must have TAIL_TOL MAX_TAPS, got {raw:?}"
            ));
        };
        match format {
            CardFormat::V1 => rows.push_str(&format!("line_ladder {tol} {taps}\n")),
            CardFormat::V2 => {
                rows.push_str(&format!("line_ladder tail_tol={tol} max_taps={taps}\n"))
            }
        }
    }
    Ok(rows)
}

fn performance(
    desc: &Description,
    records: &[String],
    pressure: f64,
    fingering: &str,
    root: &Path,
    format: CardFormat,
) -> Lowered<String> {
    let rate_f = desc.si_number("audio.rate_hz", UnitKind::Frequency)?;
    if rate_f <= 0.0 || rate_f.fract() != 0.0 || rate_f > f64::from(u32::MAX) {
        return Err("audio.rate_hz is not a whole number".into());
    }
    let rate = rate_f as u32;
    let samples =
        (desc.si_number("audio.duration_s", UnitKind::Time)? * f64::from(rate)).round_ties_even();
    if !(0.0..=9.0e15).contains(&samples) {
        return Err(format!("audio.duration_s gives {samples} samples"));
    }
    let samples = samples as u64;
    let full_scale = desc.si_str("audio.full_scale_pa", UnitKind::Pressure)?;
    let mut reed = reed_record(desc, fingering, format)?;
    if let Some(channel) = desc.option_si("reed.channel_length_m", fingering, UnitKind::Length)? {
        match format {
            CardFormat::V1 => reed.push_str(&format!("\nslit_length {channel}")),
            CardFormat::V2 => reed.push_str(&format!("\nslit_length length={channel}m")),
        }
    }
    if desc.has("reed.staple_recovery_cp") || desc.has("reed.staple_recovery_area_m2") {
        let cp = desc.need("reed.staple_recovery_cp")?;
        let area = desc.si_str("reed.staple_recovery_area_m2", UnitKind::Area)?;
        match format {
            CardFormat::V1 => reed.push_str(&format!("\nstaple_recovery {cp} {area}")),
            CardFormat::V2 => reed.push_str(&format!(
                "\nstaple_recovery c_p={cp} constriction_area={area}m2"
            )),
        }
    }
    if let Some(cc) = desc.option("reed.contraction", fingering)? {
        match format {
            CardFormat::V1 => reed.push_str(&format!("\ncontraction {cc}")),
            CardFormat::V2 => reed.push_str(&format!("\ncontraction c_c={cc}")),
        }
    }
    let exterior = if desc.has_prefix("exterior.") {
        format!("exterior {}\n", gas_record(desc, "exterior", root, format)?)
    } else {
        String::new()
    };
    let observer_law = if desc.has("observer.law") {
        let law = desc.need("observer.law")?;
        match format {
            CardFormat::V1 => format!("observer_law {law}\n"),
            CardFormat::V2 => format!("observer_law law={law}\n"),
        }
    } else {
        String::new()
    };
    let termination = desc.need("observer.termination")?;
    let observer = observer_row(desc, format)?;
    let compile = compile_limits_row(desc, format)?;
    let (schema, audio_row, term_row, seg_head, seg_body) = match format {
        CardFormat::V1 => (
            REED_PERFORMANCE_SCHEMA,
            format!("audio {rate} {samples} {full_scale}"),
            format!("termination {termination}"),
            format!("segments {}", records.len()),
            records.join("\n"),
        ),
        CardFormat::V2 => {
            let v2_segs = records
                .iter()
                .map(|r| segment_to_v2(r))
                .collect::<Lowered<Vec<_>>>()?;
            (
                REED_PERFORMANCE_SCHEMA_V2,
                format!("audio rate={rate}Hz samples={samples} full_scale={full_scale}Pa"),
                format!("termination kind={termination}"),
                format!("segments count={}", v2_segs.len()),
                v2_segs.join("\n"),
            )
        }
    };
    Ok(format!(
        "{schema}\n{audio_row}\nambient {}\nreed {reed}\n{}{observer}\n\
         {exterior}{observer_law}{term_row}\n{seg_head}\n{seg_body}\n{}{compile}\nschedule\n{}",
        gas_record(desc, "ambient", root, format)?,
        tongue_record(desc, format)?,
        tail_rows(desc, records, fingering, format)?,
        gesture(desc, pressure)?,
    ))
}

struct Fingering {
    name: String,
    written: String,
    concert: String,
    register: String,
    open_holes: String,
    source_id: Option<String>,
}

impl Fingering {
    fn open_numbers(&self) -> Lowered<BTreeSet<i64>> {
        let mut open = BTreeSet::new();
        if self.open_holes != "-" {
            for hole in self.open_holes.split(',') {
                let number = hole
                    .parse::<i64>()
                    .map_err(|_| format!("fingering {} opens {hole:?}", self.name))?;
                if !open.insert(number) {
                    return Err(format!("fingering {} repeats hole {number}", self.name));
                }
            }
        }
        Ok(open)
    }
}

/// The chart's rows plus each `fingering.<name>` row, placed before the first row of higher written pitch.
fn fingerings(desc: &Description, root: &Path) -> Lowered<Vec<Fingering>> {
    let path = root.join(desc.need("fingering_chart")?);
    let origin = path.display().to_string();
    // A standalone chart may live outside the geometry directory. A chart
    // belonging to a different specimen can name valid but unrelated holes.
    let chart = path.canonicalize().map_err(|e| format!("{origin}: {e}"))?;
    if let Some(owner) = chart.parent().filter(|p| p.join("specimen.tsv").is_file()) {
        let specimen = root.join(desc.need("specimen_dir")?);
        let expected = specimen
            .canonicalize()
            .map_err(|e| format!("{}: {e}", specimen.display()))?;
        if owner != expected {
            return Err(format!(
                "fingering chart {origin} does not belong to {}",
                specimen.display()
            ));
        }
    }
    let mut rows = Vec::new();
    let mut names = BTreeSet::new();
    for row in table(&path, "frankensim.specimen-fingerings.v1")? {
        let get = |name: &str| field(&row, name, &origin).map(str::to_owned);
        let name = get("fingering")?;
        if !names.insert(name.clone()) {
            return Err(format!("{origin}: duplicate fingering {name}"));
        }
        rows.push(Fingering {
            name,
            written: get("written")?,
            concert: get("concert")?,
            register: get("register")?,
            open_holes: get("open_holes")?,
            source_id: row.get("source_id").cloned(),
        });
    }
    for (key, value) in desc
        .keys
        .iter()
        .filter(|(key, _)| key.starts_with("fingering."))
    {
        let fields: Vec<&str> = value.split_whitespace().collect();
        let &[written, concert, register, open_holes] = fields.as_slice() else {
            return Err(format!("{key} needs WRITTEN CONCERT REGISTER OPEN_HOLES"));
        };
        let name = &key["fingering.".len()..];
        if rows.iter().any(|row: &Fingering| row.name == name) {
            return Err(format!(
                "{key} repeats a fingering the chart already prints"
            ));
        }
        let pitch = midi(written)?;
        let mut at = rows.len();
        for (index, row) in rows.iter().enumerate() {
            if midi(&row.written)? > pitch {
                at = index;
                break;
            }
        }
        rows.insert(
            at,
            Fingering {
                name: name.to_owned(),
                written: written.to_owned(),
                concert: concert.to_owned(),
                register: register.to_owned(),
                open_holes: open_holes.to_owned(),
                source_id: None,
            },
        );
    }
    for key in desc.keys.keys().filter(|key| key.starts_with("at.")) {
        let (name, rest) = key[3..].split_once('.').unwrap_or((&key[3..], ""));
        if !rows.iter().any(|row| row.name == name) {
            return Err(format!(
                "{key} names fingering {name}, which neither the chart nor a fingering.* row declares"
            ));
        }
        if !PER_NOTE_KEYS.contains(&rest) {
            return Err(format!(
                "{key}: {rest} is not one of the per-note keys {}",
                PER_NOTE_KEYS.join(", ")
            ));
        }
    }
    // A mislabeled note would select the wrong pressure or masquerade
    // as a bore error. Other charts can use transposition or local notation.
    if let Some(basis) = desc.get("chart.pitch_basis") {
        if basis != "concert" {
            return Err(format!("unsupported chart.pitch_basis {basis:?}"));
        }
        for row in &rows {
            if row.written != row.concert || row.name != row.concert.to_ascii_lowercase() {
                return Err(format!(
                    "{origin}: fingering {} must match written {} and concert {}",
                    row.name, row.written, row.concert
                ));
            }
        }
    }
    Ok(rows)
}

/// The cards (file name, text) of every fingering, or of the one named, and their index.tsv text.
#[cfg(test)]
pub(super) fn lower(
    desc: &Description,
    root: &Path,
    wanted: Option<&str>,
) -> Lowered<(Vec<(String, String)>, String)> {
    lower_cards(desc, root, wanted, CardFormat::V1)
}

/// Lower to either v1 (positional, byte-identical to committed cards) or v2 (named, dimensioned).
pub(super) fn lower_cards(
    desc: &Description,
    root: &Path,
    wanted: Option<&str>,
    format: CardFormat,
) -> Lowered<(Vec<(String, String)>, String)> {
    let specimen = root.join(desc.need("specimen_dir")?);
    let dims = dimensions(&specimen)?;
    let chart = fingerings(desc, root)?;
    let curve = pressure_curve(desc, root)?;
    let reach: i32 = desc
        .need("player.extrapolation_semitones_max")?
        .parse()
        .map_err(|_| "player.extrapolation_semitones_max is not a whole number")?;
    let step = desc.si_number("player.pressure_round_pa", UnitKind::Pressure)?;
    let level = desc.need("player.level")?;
    let prefix = desc.need("output.prefix")?;
    let mut cards: Vec<(String, String)> = Vec::new();
    let mut index = vec![INDEX_HEADER.to_owned()];
    for row in chart
        .iter()
        .filter(|row| wanted.is_none_or(|name| name == row.name))
    {
        let open = row.open_numbers()?;
        let note = midi(&row.concert)?;
        let (pressure, rule) = pressure_for(desc, curve.as_deref(), note, reach, step, &row.name)?;
        let duct = instrument_duct(desc, &dims, &open)?;
        let records = duct_records(desc, &duct)?;
        let name = format!("{prefix}.{level}.{}.performance", uiowa_name(note));
        if cards.iter().any(|(existing, _)| *existing == name) {
            return Err(format!(
                "fingering {} lowers to {name}, which another fingering already wrote",
                row.name
            ));
        }
        let holes = records.iter().filter(|r| r.starts_with("hole ")).count();
        index.push(format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{rule}\t{}\t{holes}\t{name}",
            row.name,
            row.written,
            uiowa_name(note),
            row.register,
            row.open_holes,
            num(pressure),
            records.len()
        ));
        cards.push((
            name,
            performance(desc, &records, pressure, &row.name, root, format)?,
        ));
    }
    if let Some(name) = wanted.filter(|_| cards.is_empty()) {
        return Err(format!(
            "no fingering {name} in the chart or the description's fingering.* rows"
        ));
    }
    Ok((cards, index.join("\n") + "\n"))
}

fn write_new(path: &Path, bytes: &[u8]) -> Lowered<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("refusing to write {}: {e}", path.display()))?;
    file.write_all(bytes)
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn extract_format_flag(args: &[String]) -> Lowered<(CardFormat, Vec<String>)> {
    let mut format = CardFormat::V2;
    let mut seen = false;
    let mut remaining = Vec::with_capacity(args.len());
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--format" {
            if seen {
                return Err("--format may only be supplied once".into());
            }
            seen = true;
            let value = iter
                .next()
                .map(String::as_str)
                .ok_or("--format requires v1 or v2")?;
            format = match value {
                "v1" => CardFormat::V1,
                "v2" => CardFormat::V2,
                _ => return Err(format!("--format must be v1 or v2, got {value:?}")),
            };
        } else {
            remaining.push(arg.clone());
        }
    }
    Ok((format, remaining))
}

/// Refine only the lossy taper integration. Keep the original stations, junctions,
/// bore length and inlet plane fixed, including the two exact end radii.
fn subdivide_cones(duct: Duct, n: usize) -> Duct {
    if n == 1 {
        return duct;
    }
    let mut segments = Vec::new();
    for segment in duct.segments {
        if let Segment::Cone {
            inlet_radius,
            outlet_radius,
            length,
        } = segment
        {
            let mut start = inlet_radius;
            for i in 1..=n {
                let end = if i == n {
                    outlet_radius
                } else {
                    inlet_radius + (outlet_radius - inlet_radius) * (i as f64 / n as f64)
                };
                segments.push(Segment::Cone {
                    inlet_radius: start,
                    outlet_radius: end,
                    length: length / n as f64,
                });
                start = end;
            }
        } else {
            segments.push(segment);
        }
    }
    Duct { segments }
}

const IMPEDANCE_USAGE: &str = "usage: music_render instrument DESCRIPTION.tsv --impedance FINGERING LOW_HZ HIGH_HZ POINTS TEMPERATURE_K STATIC_PA SUBDIVISIONS [--described-holes]";

/// A passive, uniform dry-air comparison across specimens. No pressure curve,
/// reed, tuning target, or audio card participates in this calculation.
fn passive_impedance(
    desc: &Description,
    root: &Path,
    name: &str,
    args: &[String],
) -> Lowered<String> {
    use super::json::json_string;
    let (args, described) = match args {
        [grid @ .., flag] if flag == "--described-holes" => (grid, true),
        _ => (args, false),
    };
    let [low, high, points, temp, pressure, subdivisions] = args else {
        return Err(IMPEDANCE_USAGE.into());
    };
    let lo = TAU * parse_f64(low, "LOW_HZ")?;
    let hi = TAU * parse_f64(high, "HIGH_HZ")?;
    let count = points
        .parse::<usize>()
        .ok()
        .filter(|n| (3..=8193).contains(n))
        .ok_or("POINTS must be an integer in 3..=8193")?;
    let n = subdivisions
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=16).contains(n))
        .ok_or("SUBDIVISIONS must be an integer in 1..=16")?;
    if !(lo > 0.0 && hi > lo && (hi * count as f64).is_finite()) {
        return Err("expected finite 0 < LOW_HZ < HIGH_HZ".into());
    }
    let temperature_k = parse_f64(temp, "TEMPERATURE_K")?;
    let pressure_pa = parse_f64(pressure, "STATIC_PA")?;
    let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), temperature_k, pressure_pa)
        .map_err(|e| format!("invalid dry-air state: {e:?}"))?;
    let row = fingerings(desc, root)?
        .into_iter()
        .find(|row| row.name == name)
        .ok_or_else(|| format!("no fingering {name} in the chart or description"))?;
    let specimen = desc.need("specimen_dir")?;
    let dims = dimensions(&root.join(specimen))?;
    let duct = instrument_duct(desc, &dims, &row.open_numbers()?)?;
    let mut size = duct.segments.len();
    let mut holes = 0;
    for segment in &duct.segments {
        match segment {
            Segment::Cone { .. } => size += n - 1,
            Segment::ToneHole { .. } => holes += 1,
            _ => {}
        }
    }
    if size > 2_000_000 / count {
        return Err(
            "sweep exceeds 2000000 segment evaluations, reduce POINTS or SUBDIVISIONS".into(),
        );
    }
    let duct = subdivide_cones(duct, n);
    let (lengths, interaction) = if described {
        (
            hole_lengths(desc, name)?,
            hole_interaction(desc)?.map(|(_, law)| law),
        )
    } else {
        (None, None)
    };
    let loss = LossModel::Bessel;
    let termination = Termination::FlangedOpen;
    let failure = |e| format!("passive impedance for {name}: {e}");
    let sweep = if lengths.is_none() && interaction.is_none() {
        impedance_sweep(&duct, &gas, lo, hi, count, loss, termination).map_err(failure)?
    } else {
        let mut bore = GasFieldDuct::uniform(&duct, &gas).map_err(failure)?;
        if lengths.is_some() {
            bore = bore.with_printed_hole_lengths();
        }
        if let Some(law) = interaction {
            bore = bore.with_open_hole_interaction(law);
        }
        // Same inclusive angular-frequency grid as fs_duct::impedance_sweep.
        (0..count)
            .map(|i| {
                let omega = lo + (hi - lo) * i as f64 / (count - 1) as f64;
                bore.response(omega, loss, termination, None)
                    .map_err(|e| format!("{} at {} Hz", failure(e), omega / TAU))
            })
            .collect::<Lowered<Vec<_>>>()?
    };
    let mut fallback = Vec::new();
    let mut samples = Vec::with_capacity(count);
    let mut previous = 0.0;
    for (i, sample) in sweep.iter().enumerate() {
        if sample.composition == fs_duct::compose::CompositionMode::ScatteringIndependentHoles {
            fallback.push(i);
        }
        let hz = sample.omega / TAU;
        let z = sample.impedance;
        if hz <= previous || !hz.is_finite() || !z.abs().is_finite() {
            return Err("non-increasing or nonfinite impedance sample".into());
        }
        samples.push(format!("[{hz},{},{}]", z.re, z.im));
        previous = hz;
    }
    let peaks = impedance_peaks(&sweep);
    let interaction = interaction.map_or_else(
        || "null".into(),
        |law| {
            format!(
                "{{\"law\":\"tmmi\",\"epsilon\":{},\"piston\":{}}}",
                law.epsilon(),
                law.is_piston()
            )
        },
    );
    Ok(format!(
        "{{\"schema\":\"frankensim.passive-impedance.v1\",\"description_id\":{},\"specimen_dir\":{},\
         \"fingering_chart\":{},\"fingering_source_id\":{},\"fingering\":{},\"concert\":{},\"open_holes\":{},\
         \"written\":{},\"register\":{},\"described_holes\":{described},\"hole_lengths\":{},\
         \"open_hole_interaction\":{interaction},\"independent_fallback_indices\":{fallback:?},\
         \"scope\":\"passive bore only, no played pitch\",\"gas\":\"dry_air_ussa1976\",\
         \"temperature_k\":{temperature_k},\"static_pa\":{pressure_pa},\"loss\":\"Bessel\",\
         \"termination\":\"FlangedOpen\",\"subdivisions\":{n},\"segments\":{size},\"tone_holes\":{holes},\
         \"columns\":[\"hz\",\"real_pa_s_m3\",\"imag_pa_s_m3\"],\"samples\":[{}],\"peak_indices\":{peaks:?}}}",
        json_string(desc.need("description_id")?),
        json_string(specimen),
        json_string(desc.need("fingering_chart")?),
        row.source_id
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".into()),
        json_string(name),
        json_string(&row.concert),
        json_string(&row.open_holes),
        json_string(&row.written),
        json_string(&row.register),
        json_string(lengths.unwrap_or("engine")),
        samples.join(",")
    ))
}

pub(super) fn run(args: &[String], gas_options: &super::thermochemical::Options) -> Lowered<()> {
    let usage = "usage: music_render instrument DESCRIPTION.tsv FINGERING OUT.wav [--format v1|v2] [wind options] | DESCRIPTION.tsv --lower OUTDIR | DESCRIPTION.tsv --lower-v2 OUTDIR | DESCRIPTION.tsv --impedance FINGERING LOW_HZ HIGH_HZ POINTS TEMPERATURE_K STATIC_PA SUBDIVISIONS [--described-holes]";
    let (Some(description), Some(second), Some(third)) = (args.first(), args.get(1), args.get(2))
    else {
        return Err(usage.into());
    };
    let root = std::env::current_dir().map_err(|e| format!("working directory: {e}"))?;
    let desc = Description::parse(&read_text(Path::new(description))?, description)?;
    if second == "--impedance" {
        if gas_options.has_any_gas_flags() {
            return Err("--impedance uses uniform dry air and refuses --gas-* overrides".into());
        }
        println!("{}", passive_impedance(&desc, &root, third, &args[3..])?);
        return Ok(());
    }
    if second == "--lower" || second == "--lower-v2" {
        if args.len() != 3 {
            return Err(usage.into());
        }
        let format = if second == "--lower-v2" {
            CardFormat::V2
        } else {
            CardFormat::V1
        };
        let (cards, index) = lower_cards(&desc, &root, None, format)?;
        let dir = Path::new(third);
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for (name, text) in &cards {
            write_new(&dir.join(name), text.as_bytes())?;
        }
        write_new(&dir.join("index.tsv"), index.as_bytes())?;
        println!(
            "{{\"suite\":\"music-render\",\"verdict\":\"lowered\",\"schema\":{},\"performances\":{},\"dir\":{}}}",
            super::json::json_string(if format == CardFormat::V2 {
                REED_PERFORMANCE_SCHEMA_V2
            } else {
                REED_PERFORMANCE_SCHEMA
            }),
            cards.len(),
            super::json::json_string(third)
        );
        return Ok(());
    }
    let (format, extra_wind_args) = extract_format_flag(&args[3..])?;
    let (cards, _) = lower_cards(&desc, &root, Some(second), format)?;
    let card: PathBuf = Path::new(third).with_extension("performance");
    if card == Path::new(third) {
        return Err(format!(
            "OUT {third} must not end in .performance: the lowered card is written there"
        ));
    }
    write_new(&card, cards[0].1.as_bytes())?;
    let card = card
        .to_str()
        .ok_or("the card path must be UTF-8")?
        .to_owned();
    let wind_args: Vec<String> = [card, third.clone()]
        .into_iter()
        .chain(extra_wind_args)
        .collect();
    let desc_gas = if gas_options.has_any_gas_flags() {
        None
    } else {
        description_gas_options(&desc, &root)?
    };
    let effective_gas = desc_gas.as_ref().unwrap_or(gas_options);
    super::wind_input::run_with_gas_options(&wind_args, effective_gas)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn clarinet_text() -> String {
        read_text(&root().join("data/instruments/descriptions/clarinet/description.tsv")).unwrap()
    }

    #[test]
    fn the_clarinet_description_lowers_to_every_committed_card_and_the_index_byte_for_byte() {
        let desc = Description::parse(&clarinet_text(), "clarinet").unwrap();
        let (cards, index) = lower(&desc, &root(), None).unwrap();
        let committed = root().join("data/instruments/descriptions/clarinet/performances");
        let mut names: Vec<String> = std::fs::read_dir(&committed)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.ends_with(".performance"))
            .collect();
        names.sort();
        let mut lowered: Vec<&String> = cards.iter().map(|(name, _)| name).collect();
        lowered.sort();
        assert_eq!(lowered, names.iter().collect::<Vec<_>>());
        assert_eq!(names.len(), 24);
        for (name, text) in &cards {
            let expected = std::fs::read_to_string(committed.join(name)).unwrap();
            assert!(*text == expected, "{name} differs from the committed card");
        }
        assert_eq!(
            index,
            std::fs::read_to_string(committed.join("index.tsv")).unwrap()
        );
    }

    #[test]
    fn one_fingering_lowers_alone_to_its_card_and_an_unknown_one_is_refused() {
        let desc = Description::parse(&clarinet_text(), "clarinet").unwrap();
        let (cards, index) = lower(&desc, &root(), Some("gs3")).unwrap();
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].0, "BbClar.mf.Gb3.performance");
        let committed = root()
            .join("data/instruments/descriptions/clarinet/performances/BbClar.mf.Gb3.performance");
        assert!(cards[0].1 == std::fs::read_to_string(committed).unwrap());
        assert_eq!(index.lines().count(), 2);
        let refused = lower(&desc, &root(), Some("zz9")).err().unwrap();
        assert!(refused.contains("no fingering zz9"), "{refused}");
    }

    #[test]
    fn passive_double_reeds_use_the_chart_without_a_player() {
        // G3: changing the input holes must change the passive response even
        // when the description has no player-pressure curve for that note.
        let args = ["20", "620", "301", "293.15", "101325", "1"].map(String::from);
        for (file, notes) in [
            ("bassoon/description.tsv", ["d2", "c3"]),
            ("bassoon/description-d2.tsv", ["d2", "c3"]),
            ("oboe/description.tsv", ["a4", "c5"]),
            ("oboe/description-conservatoire-v1.tsv", ["a4", "c5"]),
        ] {
            let path = root().join("data/instruments/descriptions").join(file);
            let mut desc = Description::parse(&read_text(&path).unwrap(), file).unwrap();
            desc.keys.retain(|k, _| !k.starts_with("player."));
            let [a, b] = notes.map(|note| {
                let json = passive_impedance(&desc, &root(), note, &args).unwrap();
                assert!(json.contains(&format!("\"fingering\":\"{note}\"")));
                if file == "bassoon/description-d2.tsv" && note == "c3" {
                    assert!(json.contains("almenraeder-1824-r10-r11-resolved-by-tmm-authored"));
                }
                assert_eq!(json.matches("],[").count(), 300);
                assert!(!json.contains("\"peak_indices\":[]"));
                json.split_once("\"samples\":").unwrap().1.to_owned()
            });
            assert_ne!(a, b, "{file}");
        }
    }

    #[test]
    fn passive_described_holes_follow_the_card_and_the_octave_vent() {
        // G3: the same gas, grid and player-free input, changing only
        // the hole laws or the oboe's octave vent (hole 3).
        let args = [
            "240",
            "700",
            "3",
            "293.15",
            "101325",
            "1",
            "--described-holes",
        ]
        .map(String::from);
        let read = |file: &str| {
            let path = root().join("data/instruments/descriptions").join(file);
            Description::parse(&read_text(&path).unwrap(), file).unwrap()
        };
        let scan = |desc: &Description, name: &str, grid: &[String]| {
            let json = passive_impedance(desc, &root(), name, grid).unwrap();
            let samples = json
                .split_once("\"samples\":")
                .unwrap()
                .1
                .split_once(",\"peak_indices\"")
                .unwrap()
                .0;
            eprintln!("{name} described={} {samples}", grid.len() == 7);
            samples.to_owned()
        };
        let mut oboe = read("oboe/description-conservatoire-v1.tsv");
        let bassoon = read("bassoon/description.tsv");
        assert_ne!(
            scan(&bassoon, "c3", &args),
            scan(&bassoon, "c3", &args[..6])
        );
        let vented = scan(&oboe, "g5", &args);
        assert_ne!(vented, scan(&oboe, "g4", &args));
        let compact = scan(&oboe, "g5", &args[..6]);
        assert_ne!(vented, compact);
        oboe.keys
            .insert("at.g5.tonehole.lengths".into(), "-".into());
        let interaction_only = scan(&oboe, "g5", &args);
        assert_ne!(vented, interaction_only);
        assert_ne!(interaction_only, compact);
        let json = passive_impedance(&oboe, &root(), "g5", &args).unwrap();
        assert!(json.contains("\"hole_lengths\":\"engine\""));
        assert!(json.contains("\"law\":\"tmmi\",\"epsilon\":2,\"piston\":true"));
        assert!(json.contains("\"register\":\"second\""));
        assert!(json.contains("\"independent_fallback_indices\":[]"));
        oboe.keys
            .insert("tonehole.interaction_epsilon".into(), "4 piston".into());
        let err = passive_impedance(&oboe, &root(), "g5", &args).unwrap_err();
        assert!(err.contains("tonehole.interaction_epsilon"), "{err}");
    }

    #[test]
    fn passive_sweep_refuses_bad_grids_unknown_keys_and_conflicting_stations() {
        let desc = Description::parse(&oboe_text(), "oboe").unwrap();
        let args = ["20", "620", "301", "293.15", "101325", "1"].map(String::from);
        for (index, value) in [
            (0, "0"),
            (1, "NaN"),
            (1, "19"),
            (2, "2"),
            (2, "8194"),
            (3, "inf"),
            (4, "-1"),
            (5, "0"),
            (5, "17"),
        ] {
            let mut bad = args.clone();
            bad[index] = value.into();
            assert!(passive_impedance(&desc, &root(), "a4", &bad).is_err());
        }
        let error = passive_impedance(&desc, &root(), "absent", &args).unwrap_err();
        assert!(error.contains("no fingering"));
        let mut dims = dimensions(&root().join(desc.need("specimen_dir").unwrap())).unwrap();
        let mut duplicate = dims
            .iter()
            .find(|((p, f), _)| p == "bore" && f.starts_with("station-"))
            .unwrap()
            .1
            .clone();
        *duplicate.get_mut("diameter").unwrap() *= 1.1;
        dims.insert(("bore".into(), "station-conflict".into()), duplicate);
        assert!(bore_knots(&dims).unwrap_err().contains("conflicting"));
    }

    // Locate the first interior maximum without using concert pitch.
    // The second sweep resolves its frequency to a 0.01 Hz grid.
    fn first_peak_hz(duct: &Duct) -> f64 {
        let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101325.0).unwrap();
        let sweep = |lo, hi, count| {
            impedance_sweep(
                duct,
                &gas,
                TAU * lo,
                TAU * hi,
                count,
                LossModel::Bessel,
                Termination::FlangedOpen,
            )
            .unwrap()
        };
        let coarse = sweep(20.0, 620.0, 601);
        let center = coarse[impedance_peaks(&coarse)[0]].omega / TAU;
        let fine = sweep(center - 1.0, center + 1.0, 201);
        fine[impedance_peaks(&fine)[0]].omega / TAU
    }

    #[test]
    #[ignore = "M8-W3f source resolution gate, run explicitly for the two historical specimens"]
    fn passive_historical_station_ladder() {
        // G3: thin the axial stations, retaining endpoints, all directly
        // reported at-hole diameters and every chimney. No thinning in audio.
        let mut worst = 0.0_f64;
        for (file, notes) in [
            ("bassoon/description-d2.tsv", ["d2", "c3"]),
            ("oboe/description.tsv", ["a4", "c5"]),
        ] {
            let path = root().join("data/instruments/descriptions").join(file);
            let desc = Description::parse(&read_text(&path).unwrap(), file).unwrap();
            let dims = dimensions(&root().join(desc.need("specimen_dir").unwrap())).unwrap();
            let mut stations: Vec<_> = dims
                .iter()
                .filter(|((p, f), _)| p == "bore" && f.starts_with("station-"))
                .map(|(key, values)| (values["axial-position"], key))
                .collect();
            stations.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert!(stations.len() > 4);
            let chart = fingerings(&desc, &root()).unwrap();
            for note in notes {
                let open = chart
                    .iter()
                    .find(|r| r.name == note)
                    .unwrap()
                    .open_numbers()
                    .unwrap();
                let hz = [4, 2, 1].map(|stride| {
                    let mut subset = dims.clone();
                    for (i, (_, key)) in stations.iter().enumerate() {
                        if i % stride != 0 && i + 1 < stations.len() {
                            subset.remove(*key);
                        }
                    }
                    first_peak_hz(&instrument_duct(&desc, &subset, &open).unwrap())
                });
                let delta = 1200.0 * (hz[2] / hz[1]).log2();
                eprintln!("{file} {note} stride_4_2_1_Hz={hz:?} last_delta_cents={delta}");
                worst = worst.max(delta.abs());
            }
        }
        assert!(worst <= 2.0, "M8-W3f station ladder moved {worst} cents");
    }

    #[test]
    fn passive_cone_refinement_preserves_the_first_peak_and_sees_a_closed_hole() {
        for (file, note) in [
            ("bassoon/description.tsv", "c3"),
            ("oboe/description-conservatoire-v1.tsv", "a4"),
        ] {
            let path = root().join("data/instruments/descriptions").join(file);
            let desc = Description::parse(&read_text(&path).unwrap(), file).unwrap();
            let dims = dimensions(&root().join(desc.need("specimen_dir").unwrap())).unwrap();
            let row = fingerings(&desc, &root())
                .unwrap()
                .into_iter()
                .find(|r| r.name == note)
                .unwrap();
            let mut open = row.open_numbers().unwrap();
            let duct = instrument_duct(&desc, &dims, &open).unwrap();
            let hz = [1, 2, 4].map(|n| first_peak_hz(&subdivide_cones(duct.clone(), n)));
            let hole = open.pop_first().unwrap();
            let altered = instrument_duct(&desc, &dims, &open).unwrap();
            let changed = first_peak_hz(&subdivide_cones(altered, 4));
            let shift = 1200.0 * (changed / hz[2]).log2().abs();
            eprintln!(
                "{file} {note} peaks_Hz={hz:?} closed_hole={hole} altered_Hz={changed} delta_cents={shift}"
            );
            assert!(
                hz.windows(2)
                    .all(|p| 1200.0 * (p[1] / p[0]).log2().abs() <= 2.0)
            );
            assert!(shift > 10.0);
        }
    }

    #[test]
    fn bassoon_crossover_rejects_foreign_charts_and_missing_holes() {
        // G3: historical C3 uses numbers found on the modern instrument too.
        // A hole-existence check alone would let the wrong chart through.
        let dir = root().join("data/instruments/descriptions/bassoon");
        let read =
            |file: &str| Description::parse(&read_text(&dir.join(file)).unwrap(), file).unwrap();
        let mut modern = read("description.tsv");
        let mut mislabeled = read("description.tsv");
        mislabeled.keys.remove("output.prefix");
        mislabeled
            .keys
            .insert("fingering.d4".into(), "D4 C3 second 9".into());
        let err = fingerings(&mislabeled, &root()).err().unwrap();
        assert!(err.contains("concert C3"), "{err}");
        let old = read("description-d2.tsv");
        let dims = dimensions(&root().join(old.need("specimen_dir").unwrap())).unwrap();
        let missing = instrument_duct(&old, &dims, &BTreeSet::from([25, 26])).unwrap_err();
        assert!(missing.contains("hole 25 absent"), "{missing}");
        modern.keys.insert(
            "fingering_chart".into(),
            old.need("fingering_chart").unwrap().into(),
        );
        for format in [CardFormat::V1, CardFormat::V2] {
            let err = lower_cards(&modern, &root(), Some("c3"), format).unwrap_err();
            assert!(err.contains("does not belong"), "{err}");
        }
    }

    #[test]
    fn a_missing_key_and_a_stray_per_note_row_are_refused_by_name() {
        let without_rate: String = clarinet_text()
            .lines()
            .filter(|line| !line.starts_with("audio.rate_hz\t"))
            .map(|l| format!("{l}\n"))
            .collect();
        let desc = Description::parse(&without_rate, "clarinet").unwrap();
        let refused = lower(&desc, &root(), Some("e3")).err().unwrap();
        assert_eq!(refused, "description is missing audio.rate_hz");
        let stray = format!(
            "{}at.zz.tonehole.lengths\t-\t-\tauthored\t-\n",
            clarinet_text()
        );
        let refused = lower(
            &Description::parse(&stray, "clarinet").unwrap(),
            &root(),
            None,
        )
        .err()
        .unwrap();
        assert!(refused.contains("names fingering zz"), "{refused}");
        let wrong = format!(
            "{}at.e3.observer.law\tnone\t-\tauthored\t-\n",
            clarinet_text()
        );
        let refused = lower(
            &Description::parse(&wrong, "clarinet").unwrap(),
            &root(),
            None,
        )
        .err()
        .unwrap();
        assert!(
            refused.contains("is not one of the per-note keys"),
            "{refused}"
        );
        let unknown = clarinet_text().replace(
            "reed.channel_length_m\t0.0014\t",
            "reed.channel_length_m\tUNKNOWN\t",
        );
        let refused = lower(
            &Description::parse(&unknown, "clarinet").unwrap(),
            &root(),
            Some("e3"),
        )
        .err()
        .unwrap();
        assert!(
            refused.contains("reed.channel_length_m is empty or UNKNOWN"),
            "{refused}"
        );
    }

    #[test]
    fn numbers_are_spelled_as_the_python_lowerer_spells_them() {
        assert_eq!(
            py_repr(3.8050000000000004e-06).unwrap(),
            "3.8050000000000004e-06"
        );
        assert_eq!(py_repr(659.0260000000001).unwrap(), "659.0260000000001");
        assert_eq!(py_repr(0.11397702454754344).unwrap(), "0.11397702454754344");
        assert_eq!(py_repr(1e16).unwrap(), "1e+16");
        assert_eq!(py_repr(1e15).unwrap(), "1000000000000000.0");
        assert_eq!(py_repr(1e-4).unwrap(), "0.0001");
        assert_eq!(py_repr(1e-5).unwrap(), "1e-05");
        assert_eq!(py_repr(-2.5).unwrap(), "-2.5");
        assert_eq!(num(0.1 + 0.2), "0.3");
        assert_eq!(num(-1e-12), "0");
        assert_eq!(num(12.0), "12");
        assert_eq!(exp(1800.0), "1.8e3");
        assert_eq!(exp(0.02), "2e-2");
        assert_eq!(exp(-0.0), "0e0");
        assert_eq!(round10(0.15 - 0.035), 0.115);
        assert_eq!(uiowa_name(midi("F#5").unwrap()), "Gb5");
        assert_eq!(uiowa_name(midi("D#3").unwrap()), "Eb3");
    }

    #[test]
    fn a_pressure_table_interpolates_holds_one_step_and_refuses_beyond() {
        let desc = Description::parse(&clarinet_text(), "clarinet").unwrap();
        let curve = [(60, 1000.0), (64, 2000.0), (67, 2600.0)];
        assert_eq!(
            pressure_for(&desc, Some(&curve), 62, 1, 1.0, "e3").unwrap(),
            (1500.0, "interpolated")
        );
        assert_eq!(
            pressure_for(&desc, Some(&curve), 64, 1, 1.0, "e3").unwrap(),
            (2000.0, "tabulated")
        );
        assert_eq!(
            pressure_for(&desc, Some(&curve), 59, 1, 1.0, "e3").unwrap(),
            (1000.0, "held-nearest")
        );
        assert_eq!(
            pressure_for(&desc, Some(&curve), 68, 1, 1.0, "e3").unwrap(),
            (2600.0, "held-nearest")
        );
        let refused = pressure_for(&desc, Some(&curve), 57, 1, 1.0, "e3")
            .err()
            .unwrap();
        assert!(
            refused.contains("A3 lies more than 1 semitones outside"),
            "{refused}"
        );
        assert_eq!(
            pressure_for(&desc, None, 62, 1, 1.0, "e3").unwrap(),
            (1800.0, "fixed-operating-point")
        );
    }

    fn oboe_text() -> String {
        read_text(&root().join("data/instruments/descriptions/oboe/description.tsv")).unwrap()
    }

    fn duduk_text() -> String {
        read_text(&root().join("data/instruments/descriptions/duduk/description.tsv")).unwrap()
    }

    #[test]
    fn clarinet_oboe_and_duduk_lower_to_named_dimensioned_v2_and_match_v1_exact_and_pcm() {
        use fs_couple::pcm_wav::observation::{ObservationPolicy, PressureRenderer};
        use fs_couple::render::schedule::reed::{ReedPerformance, lower_v2_header_to_v1};

        for (label, text, expected_count) in [
            ("clarinet", clarinet_text(), 24usize),
            ("oboe", oboe_text(), 14usize),
            ("duduk", duduk_text(), 11usize),
        ] {
            let desc = Description::parse(&text, label).unwrap();
            let (v1_cards, v1_idx) = lower_cards(&desc, &root(), None, CardFormat::V1).unwrap();
            let (v2_cards, v2_idx) = lower_cards(&desc, &root(), None, CardFormat::V2).unwrap();
            assert_eq!(v1_cards.len(), expected_count, "{label}");
            assert_eq!(v2_cards.len(), expected_count, "{label}");
            assert_eq!(v1_idx, v2_idx, "{label} index");
            for ((n1, c1), (n2, c2)) in v1_cards.iter().zip(&v2_cards) {
                assert_eq!(n1, n2);
                assert!(c1.starts_with("frankensim-reed-performance-v1\n"));
                assert!(c2.starts_with("frankensim-reed-performance-v2\n"));
                let (h1, s1) = c1.split_once("\nschedule\n").unwrap();
                let (h2, s2) = c2.split_once("\nschedule\n").unwrap();
                assert_eq!(s1, s2, "{label}/{n2} schedule differs");
                for line in h2.lines().skip(1) {
                    for tok in line.split_ascii_whitespace().skip(1) {
                        assert!(
                            tok.contains('='),
                            "{label}/{n2}: positional token {tok:?} in v2 line {line:?}"
                        );
                    }
                }
                let round_tripped = lower_v2_header_to_v1(h2).unwrap();
                assert_eq!(round_tripped, h1, "{label}/{n2} v2->v1 header mismatch");
            }
        }

        // Fast debug-mode PCM bit-identity on oboe A4 (coarse receiver quadrature so
        // debug TMM finishes quickly) loading gas packs via description environment rows.
        let pack_bytes = super::super::wind_input::card_species_pack_bytes();
        let mut short = oboe_text()
            .replace("audio.rate_hz\t96000\tHz", "audio.rate_hz\t24000\tHz")
            .replace(
                "gesture.control_rate_hz\t48000\tHz",
                "gesture.control_rate_hz\t24000\tHz",
            )
            .replace("audio.duration_s\t2.65\ts", "audio.duration_s\t0.01\ts")
            .replace(
                "observer.record\tbaffled_outlet 0 0 0.5 32 128 4800",
                "observer.record\tbaffled_outlet 0 0 0.5 8 16 2400",
            )
            .replace(
                "gesture.attack_start_s\t0.15\ts",
                "gesture.attack_start_s\t0.002\ts",
            )
            .replace("gesture.attack_s\t0.02\ts", "gesture.attack_s\t0.001\ts")
            .replace(
                "gesture.release_start_s\t2.45\ts",
                "gesture.release_start_s\t0.007\ts",
            )
            .replace("gesture.release_s\t0.06\ts", "gesture.release_s\t0.001\ts");
        let mut map = BTreeMap::new();
        for (sp, s_bytes, n_bytes, t_bytes) in &pack_bytes {
            let sp_p = format!("packs/{sp}.species.pack");
            let n_p = format!("packs/{sp}.nasa9.pack");
            let t_p = format!("packs/{sp}.transport.pack");
            short.push_str(&format!(
                "environment.gas_component.{sp}\t{sp_p} {n_p} {t_p}\tpath\tauthored\t-\n"
            ));
            map.insert(PathBuf::from(&sp_p), s_bytes.clone());
            map.insert(PathBuf::from(&n_p), n_bytes.clone());
            map.insert(PathBuf::from(&t_p), t_bytes.clone());
        }
        short.push_str("environment.gas_water\tH2O\t-\tauthored\t-\n");
        short.push_str("environment.gas_phase\tfrozen\t-\tauthored\t-\n");

        let sdesc = Description::parse(&short, "oboe-short").unwrap();
        let env_gas = description_gas_options(&sdesc, Path::new(""))
            .unwrap()
            .expect("description gas environment");
        let loaded_gas = env_gas
            .load_with(|p| {
                map.get(p)
                    .cloned()
                    .ok_or_else(|| format!("missing test pack {}", p.display()))
            })
            .unwrap();
        let bindings = loaded_gas.bindings();
        let registry = loaded_gas.registry(&bindings);

        let (s1, _) = lower_cards(&sdesc, &root(), Some("a4"), CardFormat::V1).unwrap();
        let (s2, _) = lower_cards(&sdesc, &root(), Some("a4"), CardFormat::V2).unwrap();
        let mut p1 = ReedPerformance::from_bytes_with_gas_sources(
            s1[0].1.as_bytes(),
            64,
            ObservationPolicy::Acceptance,
            registry.as_ref(),
        )
        .unwrap();
        let mut p2 = ReedPerformance::from_bytes_with_gas_sources(
            s2[0].1.as_bytes(),
            64,
            ObservationPolicy::Acceptance,
            registry.as_ref(),
        )
        .unwrap();
        assert_eq!(p1.info().sample_rate_hz, p2.info().sample_rate_hz);
        assert_eq!(p1.info().samples, p2.info().samples);
        assert_eq!(p1.info().segments, p2.info().segments);
        assert_eq!(p1.info().tone_holes, p2.info().tone_holes);
        let mut b1 = vec![0.0_f64; 64];
        let mut b2 = vec![0.0_f64; 64];
        p1.block(&mut b1).unwrap();
        p2.block(&mut b2).unwrap();
        let bits1: Vec<u64> = b1.iter().map(|x| x.to_bits()).collect();
        let bits2: Vec<u64> = b2.iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits1, bits2, "oboe a4 v1 vs v2 PCM bits differ");
    }

    #[test]
    fn description_unit_checks_convert_compatible_units_and_refuse_wrong_dimensions() {
        let base = clarinet_text();
        // Compatible non-SI units convert to identical v2 cards.
        let scaled = base
            .replace(
                "reed.rest_opening_m\t0.0004\tm",
                "reed.rest_opening_m\t0.4\tmm",
            )
            .replace("audio.rate_hz\t48000\tHz", "audio.rate_hz\t48\tkHz")
            .replace(
                "audio.full_scale_pa\t20\tPa",
                "audio.full_scale_pa\t0.02\tkPa",
            )
            .replace("gesture.attack_s\t0.02\ts", "gesture.attack_s\t20\tms");
        let d_base = Description::parse(&base, "base").unwrap();
        let d_scaled = Description::parse(&scaled, "scaled").unwrap();
        let (c_base, _) = lower_cards(&d_base, &root(), Some("e3"), CardFormat::V2).unwrap();
        let (c_scaled, _) = lower_cards(&d_scaled, &root(), Some("e3"), CardFormat::V2).unwrap();
        assert_eq!(c_base[0].1, c_scaled[0].1);

        // Wrong physical dimension refuses by exact key name.
        let bad_unit = base.replace(
            "reed.rest_opening_m\t0.0004\tm",
            "reed.rest_opening_m\t0.0004\tPa",
        );
        let err = lower_cards(
            &Description::parse(&bad_unit, "bad").unwrap(),
            &root(),
            Some("e3"),
            CardFormat::V2,
        )
        .unwrap_err();
        assert!(err.contains("reed.rest_opening_m"), "{err}");
    }

    #[test]
    fn named_observer_and_compile_keys_match_positional_rows_and_refuse_conflicts() {
        let base = oboe_text();
        let d_base = Description::parse(&base, "base").unwrap();
        let (c_base, _) = lower_cards(&d_base, &root(), Some("a4"), CardFormat::V2).unwrap();

        let named_text = format!(
            "{}observer.kind\tbaffled_outlet\t-\tauthored\t-\n\
             observer.x_m\t0\tm\tauthored\t-\n\
             observer.y_m\t0\tm\tauthored\t-\n\
             observer.z_m\t0.5\tm\tauthored\t-\n\
             observer.radial_rings\t32\t-\tauthored\t-\n\
             observer.angular_points\t128\t-\tauthored\t-\n\
             observer.band_top_hz\t4800\tHz\tauthored\t-\n\
             compile.max_work\t600000\t-\tauthored\t-\n\
             compile.max_controls\t8192\t-\tauthored\t-\n",
            base.lines()
                .filter(
                    |l| !l.starts_with("observer.record\t") && !l.starts_with("compile_limits\t")
                )
                .map(|l| format!("{l}\n"))
                .collect::<String>()
        );
        let d_named = Description::parse(&named_text, "named").unwrap();
        let (c_named, _) = lower_cards(&d_named, &root(), Some("a4"), CardFormat::V2).unwrap();
        assert_eq!(c_base[0].1, c_named[0].1);

        // Mixing positional observer.record with named observer.kind refuses.
        let conflict = format!("{base}observer.kind\tbaffled_outlet\t-\tauthored\t-\n");
        let err = lower_cards(
            &Description::parse(&conflict, "conflict").unwrap(),
            &root(),
            Some("a4"),
            CardFormat::V2,
        )
        .unwrap_err();
        assert!(err.contains("observer.record"), "{err}");
    }

    #[test]
    fn description_environment_gas_packs_resolve_and_refuse_incomplete_declarations() {
        let base = clarinet_text();
        assert!(
            description_gas_options(&Description::parse(&base, "base").unwrap(), &root())
                .unwrap()
                .is_none()
        );

        let with_packs = format!(
            "{base}\
             environment.gas_component.N2\tpacks/N2.species.pack packs/N2.nasa9.pack packs/N2.transport.pack\tpath\tauthored\t-\n\
             environment.gas_component.O2\tpacks/O2.species.pack packs/O2.nasa9.pack packs/O2.transport.pack\tpath\tauthored\t-\n\
             environment.gas_water\tH2O\t-\tauthored\t-\n\
             environment.gas_phase\tfrozen\t-\tauthored\t-\n"
        );
        let opts = description_gas_options(
            &Description::parse(&with_packs, "packs").unwrap(),
            Path::new("/repo"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(opts.component_paths().len(), 2);
        assert_eq!(
            opts.component_paths()[0][0],
            PathBuf::from("/repo/packs/N2.species.pack")
        );
        assert_eq!(opts.water_species().map(SpeciesId::as_str), Some("H2O"));
        assert_eq!(opts.phase_policy(), Some(ThermochemicalPhase::FrozenGas));

        // Missing environment.gas_phase refuses by name.
        let missing_phase = format!(
            "{base}\
             environment.gas_component.N2\ta b c\tpath\tauthored\t-\n\
             environment.gas_water\tnone\t-\tauthored\t-\n"
        );
        let err = description_gas_options(
            &Description::parse(&missing_phase, "missing_phase").unwrap(),
            Path::new("/repo"),
        )
        .unwrap_err();
        assert!(err.contains("environment.gas_phase"), "{err}");

        // Wrong path arity refuses by key name.
        let bad_arity = format!(
            "{base}\
             environment.gas_component.N2\tonly_two paths\tpath\tauthored\t-\n\
             environment.gas_water\tnone\t-\tauthored\t-\n\
             environment.gas_phase\tfrozen\t-\tauthored\t-\n"
        );
        let err = description_gas_options(
            &Description::parse(&bad_arity, "bad_arity").unwrap(),
            Path::new("/repo"),
        )
        .unwrap_err();
        assert!(err.contains("environment.gas_component.N2"), "{err}");

        // Mixing environment.gas_record and environment.gas_component.* refuses.
        let mixed = format!(
            "{with_packs}\
             environment.gas_record\tpacks/room.gas\tpath\tauthored\t-\n"
        );
        let err = description_gas_options(
            &Description::parse(&mixed, "mixed").unwrap(),
            Path::new("/repo"),
        )
        .unwrap_err();
        assert!(err.contains("environment.gas_record"), "{err}");
    }

    #[test]
    fn bassoon_and_oboe_conservatoire_lower_v1_and_v2_staple_contraction_and_overrides() {
        use fs_couple::render::schedule::reed::lower_v2_header_to_v1;

        for (label, rel_path, expected_count) in [
            (
                "bassoon",
                "data/instruments/descriptions/bassoon/description.tsv",
                24usize,
            ),
            (
                "oboe-conservatoire",
                "data/instruments/descriptions/oboe/description-conservatoire-v1.tsv",
                20usize,
            ),
        ] {
            let text = read_text(&root().join(rel_path)).unwrap();
            let desc = Description::parse(&text, label).unwrap();
            let (v1_cards, v1_idx) = lower_cards(&desc, &root(), None, CardFormat::V1).unwrap();
            let (v2_cards, v2_idx) = lower_cards(&desc, &root(), None, CardFormat::V2).unwrap();
            assert_eq!(v1_cards.len(), expected_count, "{label}");
            assert_eq!(v2_cards.len(), expected_count, "{label}");
            assert_eq!(v1_idx, v2_idx, "{label} index");
            for ((n1, c1), (n2, c2)) in v1_cards.iter().zip(&v2_cards) {
                assert_eq!(n1, n2);
                let (h1, s1) = c1.split_once("\nschedule\n").unwrap();
                let (h2, s2) = c2.split_once("\nschedule\n").unwrap();
                assert_eq!(s1, s2, "{label}/{n2} schedule differs");
                for line in h2.lines().skip(1) {
                    for tok in line.split_ascii_whitespace().skip(1) {
                        assert!(
                            tok.contains('='),
                            "{label}/{n2}: positional token {tok:?} in v2 line {line:?}"
                        );
                    }
                }
                let round_tripped = lower_v2_header_to_v1(h2).unwrap();
                assert_eq!(round_tripped, h1, "{label}/{n2} v2->v1 header mismatch");
            }
            if label == "bassoon" {
                let c5 = &v1_cards
                    .iter()
                    .find(|(n, _)| n == "Bassoon.mf.C5.performance")
                    .unwrap()
                    .1;
                assert!(c5.contains("\nstaple_recovery 0.75 2.8e-5\nbaffled_outlet "));
                assert!(c5.contains("\nline_ladder 1e-6 131072\ncompile_limits "));
                assert!(c5.contains("\tpressure-pa\t3.8e3\n"));
            } else {
                let f4 = &v1_cards
                    .iter()
                    .find(|(n, _)| n == "Oboe.ff.F4.performance")
                    .unwrap()
                    .1;
                assert!(
                    f4.contains("\nstaple_recovery 0.8 4.0e-6\ncontraction 0.611\nbaffled_outlet ")
                );
                assert!(f4.contains("\tpressure-pa\t6.865e3\n"));
                let eb6 = &v1_cards
                    .iter()
                    .find(|(n, _)| n == "Oboe.ff.Eb6.performance")
                    .unwrap()
                    .1;
                assert!(eb6.contains("reed 0.00024 0.0056 16800 7.20e-6 2950 0.16\n"));
                assert!(eb6.contains("\nstaple_recovery 0.8 4.0e-6\nbaffled_outlet "));
                assert!(!eb6.contains("\ncontraction "));
                assert!(eb6.contains("\tpressure-pa\t1.14e4\n"));
            }
        }

        // Partial staple_recovery refuses by exact key name.
        let bad_staple = format!(
            "{}reed.staple_recovery_cp\t0.8\t-\tauthored\t-\n",
            oboe_text()
        );
        let err = lower_cards(
            &Description::parse(&bad_staple, "bad_staple").unwrap(),
            &root(),
            Some("a4"),
            CardFormat::V1,
        )
        .unwrap_err();
        assert!(err.contains("reed.staple_recovery_area_m2"), "{err}");

        // Malformed line_ladder refuses by key name.
        let bad_ladder = format!("{}line_ladder\t1e-6\t-\tauthored\t-\n", oboe_text());
        let err = lower_cards(
            &Description::parse(&bad_ladder, "bad_ladder").unwrap(),
            &root(),
            Some("a4"),
            CardFormat::V1,
        )
        .unwrap_err();
        assert!(err.contains("line_ladder"), "{err}");

        // Literal reed override in per-area reed mode (clarinet) refuses instead of silently dropping.
        let bad_per_area = format!(
            "{}at.e3.reed.mass_kg\t5e-6\tkg\tauthored\t-\n",
            clarinet_text()
        );
        let err = lower_cards(
            &Description::parse(&bad_per_area, "bad_per_area").unwrap(),
            &root(),
            Some("e3"),
            CardFormat::V1,
        )
        .unwrap_err();
        assert!(err.contains("at.e3.reed.mass_kg"), "{err}");

        // Malformed tonehole.interaction_epsilon refuses consistently in V1 and V2.
        let bad_mutual = clarinet_text().replace(
            "tonehole.interaction_epsilon\t2\t",
            "tonehole.interaction_epsilon\t2 bogus\t",
        );
        for fmt in [CardFormat::V1, CardFormat::V2] {
            let err = lower_cards(
                &Description::parse(&bad_mutual, "bad_mutual").unwrap(),
                &root(),
                Some("e3"),
                fmt,
            )
            .unwrap_err();
            assert!(err.contains("tonehole.interaction_epsilon"), "{err}");
        }
    }
}
