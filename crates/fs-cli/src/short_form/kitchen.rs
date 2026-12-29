//! A kitchen of appliances named as a dealer names them: whether they fit, what they connect to, and the month's bill.
//!
//! Sizes and power come from the table of generic equipment that `kitchen-run` also reads. The appliances under the
//! hood stand in one row along the back wall in the order of the file, the others along the front wall. The energy is
//! rated power times a share of it: a short file does not say what is cooked, so the appliance models have no food to
//! heat. `kitchen-run` meters and prices the month, and checks the plan.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fs_scenario::kitchen::{JsonValue as Json, write_canonical_json};

use super::heatsink::{BELOW, known, odd, positive, split};
use super::measure::Kind;
use super::picture::escape;
use super::{Assumed, By, Effect, Expanded, Face, Line, Lines, Refused};
use crate::json_read::JsonValue;
use crate::kitchen_run::{IMC_CANOPY_OVERHANG_MM, KITCHEN_RUN_REQUEST_SCHEMA, num, object, text};
use crate::kitchen_run_cli::EQUIPMENT_DIMENSIONS_TSV;

const TAKES: &str = "room, under hood, elsewhere, hood, open, runs, price and keep";
/// Between two appliances of a row [mm].
const GAP: f64 = 10.0;
const CEILING: f64 = 2.7;
/// Quarters of an hour in a day: the demand meter's window.
const DAY: usize = 96;
/// Days of a mean month.
const MONTH: f64 = 365.0 / 12.0;
/// Standard breakers up to 400 A, NEC 240.6(A).
const BREAKERS: [f64; 23] = [
    15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 125.0,
    150.0, 175.0, 200.0, 225.0, 250.0, 300.0, 350.0, 400.0,
];
const OPEN: &str = "11:00 to 22:00, busy 12:00 to 14:00, 26 days a month";
const PRICE: &str = "0.14 $/kWh, 18 $/kW, 1.35 $/therm";

/// The connection of an electric appliance whose like the table has with a flame only.
const ELECTRIC: &str = "elec:208V:3ph";

/// One row of the equipment table. Sizes in mm.
#[derive(Debug, Clone, PartialEq)]
struct Row {
    id: &'static str,
    category: &'static str,
    says: &'static str,
    size: [f64; 3],
    ports: &'static str,
}

impl Row {
    fn all() -> Vec<Self> {
        EQUIPMENT_DIMENSIONS_TSV
            .lines()
            .filter(|line| !line.starts_with('#'))
            .filter_map(|line| {
                let cells: Vec<&'static str> = line.split('\t').collect();
                let mm = |at: usize| Some((cells.get(at)?.parse::<f64>().ok()? * 1e3).round());
                Some(Self {
                    id: cells.first()?,
                    category: cells.get(1)?,
                    says: cells.get(2)?,
                    size: [mm(3)?, mm(4)?, mm(5)?],
                    ports: cells.get(10)?,
                })
            })
            .collect()
    }

    /// The parts of the connection that starts with `kind`: `elec:208V:3ph:18900W`.
    fn port(&self, kind: &str) -> Option<Vec<&'static str>> {
        self.ports
            .split(';')
            .map(|port| port.split(':').collect::<Vec<_>>())
            .find(|port| port[0] == kind)
    }

    /// The number in front of `unit` in the connection `kind`.
    fn rating(&self, kind: &str, unit: &str) -> Option<f64> {
        self.port(kind)?
            .iter()
            .find_map(|part| part.strip_suffix(unit)?.parse().ok())
    }

    fn words(&self) -> Vec<String> {
        let mut all = words(self.says);
        all.extend(words(self.id));
        all
    }

    /// Every word asked for is in the name; a number has to be the same, any other word may be cut short.
    fn answers_to(&self, asked: &[String]) -> bool {
        let own = self.words();
        !asked.is_empty()
            && asked.iter().all(|word| {
                if word.starts_with(|c: char| c.is_ascii_digit()) {
                    own.contains(word)
                } else {
                    own.iter().any(|own| own.starts_with(word))
                }
            })
    }
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '.')
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The one row of the table that a name fits. Rows alike in size and connections count as one.
fn find(line: &Line, asked: &str, rows: &[Row]) -> Result<Row, Refused> {
    if let Some(row) = rows.iter().find(|row| row.says.eq_ignore_ascii_case(asked)) {
        return Ok(row.clone());
    }
    let wanted = words(asked);
    let mut fit: Vec<&Row> = Vec::new();
    for row in rows.iter().filter(|row| row.answers_to(&wanted)) {
        if !fit
            .iter()
            .any(|other| other.size[..2] == row.size[..2] && other.ports == row.ports)
        {
            fit.push(row);
        }
    }
    let list = |rows: &[&Row]| {
        let names: Vec<String> = rows
            .iter()
            .take(8)
            .map(|row| format!("`{}`", row.says))
            .collect();
        names.join(", ")
    };
    match fit.as_slice() {
        [only] => Ok((*only).clone()),
        [] => {
            // The rows that share the most words with it.
            let shared = |row: &Row| {
                let known = |word: &&String| row.answers_to(std::slice::from_ref(*word));
                wanted.iter().filter(known).count()
            };
            let most = rows.iter().map(shared).max().unwrap_or(0);
            let near: Vec<&Row> = rows
                .iter()
                .filter(|row| most > 0 && shared(row) == most)
                .collect();
            Err(line.refused(
                format!("the equipment table has no `{asked}`"),
                if near.is_empty() {
                    "write what it is, for example `50 lb fryer`, `6-burner range` or `10-pan combi oven`"
                        .to_owned()
                } else {
                    format!("write one of these, or part of its name: {}", list(&near))
                },
            ))
        }
        several => Err(line.refused(
            format!(
                "`{asked}` fits {} appliances: {}",
                several.len(),
                list(several)
            ),
            format!("write more of the name, for example `{}`", several[0].says),
        )),
    }
}

/// An electric appliance that the table has with a flame only: of the same size, with the power that the file gives.
fn electric(line: &Line, alike: &str, power: bool, rows: &[Row]) -> Result<Row, Refused> {
    let row = find(line, alike, rows)?;
    if row.rating("gas", "W").is_none() {
        return Ok(row);
    }
    if !power {
        return Err(line.refused(
            format!("the equipment table has a `{}` with a flame only", row.says),
            format!("add the power on the nameplate: `electric {alike} at 14 kW`"),
        ));
    }
    Ok(Row {
        ports: ELECTRIC,
        ..row
    })
}

/// An appliance in its place.
#[derive(Debug, Clone, PartialEq)]
struct Stand {
    row: Row,
    /// Unlike any other in the kitchen.
    id: String,
    under_hood: bool,
    /// Its left side, seen from above with the back wall on top [mm].
    left: f64,
    gas_w: f64,
    electric_w: f64,
}

impl Stand {
    fn cold(&self) -> bool {
        self.row.category == "cold_storage"
    }

    /// Volts, phases and breaker of a circuit of its own.
    fn circuit(&self) -> Option<(f64, f64, f64)> {
        let volts = self.row.rating("elec", "V")?;
        let phases = self.row.rating("elec", "ph")?;
        let factor = if phases == 3.0 {
            fs_math::det::sqrt(3.0)
        } else {
            1.0
        };
        // A load that runs for hours takes at most 80 % of its breaker.
        let amps = self.electric_w / (volts * factor * 0.8);
        let breaker = BREAKERS.iter().copied().find(|size| *size >= amps - 1e-9);
        Some((volts, phases, breaker.unwrap_or(amps.ceil())))
    }

    fn says(&self) -> String {
        let [width, depth, _] = self.row.size;
        let mut says = format!("{width:.0} x {depth:.0} mm");
        if self.gas_w > 0.0 {
            let _ = write!(says, ", {:.1} kW of gas", self.gas_w * 1e-3);
        }
        if self.electric_w > 0.0
            && let Some((volts, phases, breaker)) = self.circuit()
        {
            let _ = write!(
                says,
                ", {:.2} kW at {volts:.0} V{}, breaker {breaker:.0} A",
                self.electric_w * 1e-3,
                if phases == 3.0 { " three-phase" } else { "" }
            );
        }
        says
    }
}

/// The appliances of one line, side by side from `from` [mm].
fn stands(line: &Line, rows: &[Row], under_hood: bool, from: f64) -> Result<Vec<Stand>, Refused> {
    let mut all: Vec<Stand> = Vec::new();
    let mut left = from;
    for part in line
        .rest
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        let (many, name) = match part.split_once(" x ") {
            Some((many, name)) if many.parse::<usize>().is_ok() => {
                (many.parse::<usize>().unwrap_or(1), name.trim())
            }
            _ => (1, part),
        };
        let (name, own) = match name.rsplit_once(" at ") {
            Some((name, power)) => (name.trim(), Some(power)),
            None => (name, None),
        };
        if !(1..=20).contains(&many) {
            return Err(line.refused(
                format!("{many} of `{name}` is not a number of appliances"),
                "1 to 20 of a kind",
            ));
        }
        let row = match (find(line, name, rows), name.strip_prefix("electric ")) {
            (Err(_), Some(alike)) => electric(line, alike.trim(), own.is_some(), rows)?,
            (row, _) => row?,
        };
        let mut gas_w = row.rating("gas", "W").unwrap_or(0.0);
        let mut electric_w = row.rating("elec", "W").unwrap_or(0.0);
        if let Some(own) = own {
            let example = "36 in flat-top griddle at 24 kW";
            let parts = split(&Line {
                rest: own.to_owned(),
                ..line.clone()
            })?;
            let watts = parts
                .first()
                .filter(|power| power.words.iter().all(|word| word == "each"))
                .and_then(|power| power.one(Kind::Power))
                .ok_or_else(|| {
                    line.refused(
                        format!("`{own}` is not the power of an appliance"),
                        format!("write for example `{example}`"),
                    )
                })?;
            let watts = positive(line, watts.si(), "the power of an appliance")?;
            match (gas_w > 0.0, electric_w > 0.0) {
                (true, _) => gas_w = watts,
                (false, true) => electric_w = watts,
                (false, false) if row.port("elec").is_some() => electric_w = watts,
                (false, false) => {
                    return Err(line.refused(
                        format!("a `{}` takes no power", row.says),
                        format!("write `{name}` alone"),
                    ));
                }
            }
        }
        for _ in 0..many {
            all.push(Stand {
                row: row.clone(),
                id: words(name).join("-"),
                under_hood,
                left,
                gas_w,
                electric_w,
            });
            left += row.size[0] + GAP;
        }
    }
    if all.is_empty() {
        return Err(line.refused(
            "it names no appliance",
            "write for example `50 lb fryer, 6-burner range`",
        ));
    }
    Ok(all)
}

/// When the kitchen works, in quarters of an hour.
#[derive(Debug, Clone, PartialEq)]
struct Hours {
    open: [bool; DAY],
    busy: [bool; DAY],
    /// Days a month, and whether the file gives them.
    days: (f64, bool),
}

fn hours(line: &Line) -> Result<Hours, Refused> {
    let odd = |what: String| line.refused(what, format!("write for example `open {OPEN}`"));
    let mut found = Hours {
        open: [false; DAY],
        busy: [false; DAY],
        days: (MONTH, false),
    };
    const WORDS: &[&str] = &[
        "open",
        "busy",
        "from",
        "to",
        "until",
        "day",
        "days",
        "a",
        "per",
        "the",
        "in",
        "month",
        "days/month",
    ];
    for part in line.rest.split(',').map(str::trim) {
        let lower = part.to_lowercase();
        let days = lower
            .split_whitespace()
            .find_map(|word| word.parse::<f64>().ok());
        if let (true, Some(days)) = (lower.contains("week"), days) {
            let month = days * MONTH / 7.0;
            return Err(line.refused(
                format!("`{part}` counts the days of a week, and the bill is for a month"),
                format!("write `{month:.0} days a month`"),
            ));
        }
        let strange = lower.split_whitespace().find(|word| {
            !WORDS.contains(word) && !word.contains(':') && word.parse::<f64>().is_err()
        });
        if let Some(word) = strange.filter(|_| days.is_some() || !lower.contains("day")) {
            return Err(odd(format!(
                "cannot read `{part}`: `{word}` means nothing here"
            )));
        }
        if lower.contains("day") {
            // `20 to 26 days` and `1 day in 2` have a second number, and `busy 10 days` is no number of open days.
            let said: Vec<&str> = lower
                .split_whitespace()
                .filter(|word| !matches!(*word, "open" | "a" | "per" | "the" | "in" | "month"))
                .collect();
            let alone = matches!(said.as_slice(), [_, "day" | "days" | "days/month"]);
            let days = days
                .filter(|days| *days > 0.0 && *days <= 31.0 && alone)
                .ok_or_else(|| odd(format!("`{part}` is not a number of days in a month")))?;
            if found.days.1 {
                return Err(odd(format!("`{part}` is a second number of days")));
            }
            found.days = (days, true);
            continue;
        }
        let said: Vec<&str> = lower
            .split_whitespace()
            .filter(|word| !matches!(*word, "open" | "from"))
            .collect();
        let (series, from, to) = match said.as_slice() {
            [from, "to" | "until", to] => (&mut found.open, from, to),
            ["busy", from, "to" | "until", to] => (&mut found.busy, from, to),
            _ => return Err(odd(format!("`{part}` is not two times of day"))),
        };
        let quarter = |word: &str| {
            let (hour, minute) = word.split_once(':')?;
            let (hour, minute) = (hour.parse::<usize>().ok()?, minute.parse::<usize>().ok()?);
            (minute < 60 && minute % 15 == 0 && hour * 60 + minute <= 24 * 60)
                .then_some(hour * 4 + minute / 15)
        };
        let (Some(from), Some(to)) = (quarter(from), quarter(to)) else {
            return Err(odd(format!(
                "`{part}` has a time that is no quarter of an hour"
            )));
        };
        // `18:00 to 02:00` goes on past midnight.
        let to = if to > from { to } else { to + DAY };
        for quarter in from..to {
            if series[quarter % DAY] {
                return Err(odd(format!("`{part}` repeats part of the same schedule")));
            }
            series[quarter % DAY] = true;
        }
    }
    if !found.open.contains(&true) {
        return Err(odd("it does not say from when to when".to_owned()));
    }
    if (0..DAY).any(|quarter| found.busy[quarter] && !found.open[quarter]) {
        return Err(odd("it is busy while it is closed".to_owned()));
    }
    Ok(found)
}

/// How much of their rated power the appliances take.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Shares {
    open: f64,
    busy: f64,
    cold: f64,
}

impl Shares {
    const ASSUMED: Self = Self {
        open: 0.25,
        busy: 0.6,
        cold: 0.4,
    };
    /// No appliance takes more.
    const RATED: Self = Self {
        open: 1.0,
        busy: 1.0,
        cold: 1.0,
    };

    /// Vary only unreported shares. Each remains bounded by the rated power.
    fn times(self, factor: f64, vary: [bool; 3]) -> Self {
        let times = |share: f64, change| {
            if change {
                (share * factor).min(1.0)
            } else {
                share
            }
        };
        Self {
            open: times(self.open, vary[0]),
            busy: times(self.busy, vary[1]),
            cold: times(self.cold, vary[2]),
        }
    }

    fn says(self) -> String {
        let percent = |share: f64| format!("{:.0} %", share * 100.0);
        format!(
            "{} of its rated power while open, {} in the busy hours, and {} day and night for what keeps cold",
            percent(self.open),
            percent(self.busy),
            percent(self.cold)
        )
    }
}

/// Read the shares and remember which of open, busy and cold the operator supplied.
fn shares(line: &Line) -> Result<(Shares, [bool; 3]), Refused> {
    const WRITE: &str = "25 %, busy 60 %, cold 40 %";
    let (mut open, mut busy, mut cold) = (None, None, None);
    let parts = split(line)?;
    known(line, &parts, &["busy", "cold", "open"], WRITE)?;
    for part in &parts {
        let share = part
            .one(Kind::Percent)
            .ok_or_else(|| odd(line, part, WRITE))?
            .si();
        if !(0.0..=1.0).contains(&share) {
            return Err(line.refused(
                "an appliance takes at most the power it is rated for",
                format!("write for example `runs {WRITE}`"),
            ));
        }
        let slots = ["open", "busy", "cold"];
        if slots.iter().filter(|word| part.says(word)).count() > 1 {
            return Err(odd(line, part, WRITE));
        }
        let slot = if part.says("busy") {
            &mut busy
        } else if part.says("cold") {
            &mut cold
        } else {
            &mut open
        };
        if slot.replace(share).is_some() {
            return Err(odd(line, part, WRITE));
        }
    }
    let given = [open.is_some(), busy.is_some(), cold.is_some()];
    let open = open.unwrap_or(Shares::ASSUMED.open);
    let day = Shares {
        open,
        busy: busy.unwrap_or(Shares::ASSUMED.busy.max(open)),
        cold: cold.unwrap_or(Shares::ASSUMED.cold),
    };
    Ok((day, given))
}

/// Prices in dollars: per kWh, per kW of the month's highest quarter of an hour, per therm.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Prices {
    energy: f64,
    peak: Option<f64>,
    gas: Option<f64>,
}

fn prices(line: &Line) -> Result<Prices, Refused> {
    let (mut energy, mut peak, mut gas) = (None, None, None);
    let parts = split(line)?;
    let words = ["electricity", "energy", "power", "peak", "gas"];
    known(line, &parts, &words, PRICE)?;
    for part in &parts {
        let [price] = part.numbers.as_slice() else {
            return Err(odd(line, part, PRICE));
        };
        let says = |words: &[&str]| words.iter().any(|word| part.says(word));
        let slot = match price.kind {
            // Gas is read by the therm only: a price for its kWh is not the one of electricity. A kWh has one price here,
            // whatever the hour.
            Kind::PerKwh if !says(&["gas", "peak"]) => &mut energy,
            Kind::PerKw if !says(&["gas"]) => &mut peak,
            Kind::PerTherm if !says(&["electricity", "peak"]) => &mut gas,
            _ => return Err(odd(line, part, PRICE)),
        };
        if slot.replace(price.si()).is_some() {
            return Err(odd(line, part, PRICE));
        }
    }
    let Some(energy) = energy else {
        return Err(line.refused(
            "it does not say what a kWh costs",
            format!("write for example `price {PRICE}`"),
        ));
    };
    Ok(Prices { energy, peak, gas })
}

struct Kitchen {
    /// Width, depth and height [mm].
    room: [f64; 3],
    stands: Vec<Stand>,
    hood: Option<Row>,
    hours: Hours,
    prices: Prices,
    id: String,
}

/// Read the lines of a kitchen and write the full file.
pub(super) fn expand(file: &Path, said: &str, mut lines: Lines) -> Result<Expanded, Refused> {
    let rows = Row::all();
    let (hoods, appliances): (Vec<Row>, Vec<Row>) = rows
        .into_iter()
        .filter(|row| !matches!(row.category, "cookware" | "utensil" | "food"))
        .partition(|row| row.category == "ventilation");
    let line = lines.need("room", "how large the room is", "6 x 5 m, 2.7 m high")?;
    let (room, height_given) = room(&line)?;
    // `under hood` is one key of two words.
    let hot = lines.take("under")?.map(|line| Line {
        rest: line
            .rest
            .strip_prefix("hood")
            .unwrap_or(&line.rest)
            .trim()
            .to_owned(),
        ..line
    });
    let elsewhere = lines.take("elsewhere")?;
    let mut all = Vec::new();
    for (line, under_hood) in [(&hot, true), (&elsewhere, false)] {
        let Some(line) = line else { continue };
        let from = if under_hood {
            IMC_CANOPY_OVERHANG_MM
        } else {
            0.0
        };
        let row = stands(line, &appliances, under_hood, from)?;
        let end = row.last().map_or(0.0, |last| last.left + last.row.size[0]);
        if end > room[0] {
            return Err(line.refused(
                format!(
                    "these stand {:.2} m wide along the wall, and the room is {:.2} m wide",
                    end * 1e-3,
                    room[0] * 1e-3
                ),
                "move some to the other line, or give the width first in `room`",
            ));
        }
        all.extend(row);
    }
    if all.is_empty() {
        return Err(Refused::new(
            None,
            "the kitchen has no appliances",
            "add a line such as `under hood 50 lb fryer, 6-burner range`",
        ));
    }
    let deepest = |under_hood: bool| {
        all.iter()
            .filter(|stand| stand.under_hood == under_hood)
            .map(|stand| stand.row.size[1])
            .fold(0.0, f64::max)
    };
    let aisle = room[1] - deepest(true) - deepest(false);
    if aisle <= 0.0 {
        return Err(line.refused(
            "the two rows of appliances meet in the middle",
            "a deeper room: write width x depth",
        ));
    }
    let hood_line = lines.take("hood")?;
    let hood = hood_of(hood_line.as_ref(), hot.as_ref(), &all, &hoods, room[0])?;
    let open = lines.need("open", "when it is open", OPEN)?;
    let hours = hours(&open)?;
    let runs = lines.take("runs")?;
    let (share, given) = runs
        .as_ref()
        .map_or(Ok((Shares::ASSUMED, [false; 3])), shares)?;
    let price = lines.need("price", "what energy costs", PRICE)?;
    let prices = prices(&price)?;
    if prices.gas.is_none() && all.iter().any(|stand| stand.gas_w > 0.0) {
        return Err(price.refused(
            "some of the appliances burn gas, and it does not say what gas costs",
            format!("write for example `price {PRICE}`"),
        ));
    }
    let keep = lines.need("keep", "what the month may cost", "bill below 4000 $")?;
    let limit = limit_of(&keep)?;
    lines.end(TAKES)?;

    // Two of a kind get a number each.
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for stand in &mut all {
        let count = seen.entry(stand.id.clone()).or_default();
        *count += 1;
        stand.id = format!("{}-{count}", stand.id);
    }
    let kitchen = Kitchen {
        room,
        stands: all,
        hood,
        hours,
        prices,
        id: format!(
            "short-file-{}",
            fs_blake3::hash_bytes(said.as_bytes()).to_hex()
        ),
    };
    let title = file
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let full = kitchen.request(share, &kitchen.hours, prices)?;
    // Match the three branches of the quarter-hour schedule. A kitchen with
    // no cold appliances, for example, never uses the cold share.
    let warm = kitchen.stands.iter().any(|stand| !stand.cold());
    let omitted = [
        !given[0] && warm && (0..DAY).any(|t| kitchen.hours.open[t] && !kitchen.hours.busy[t]),
        !given[1] && warm && kitchen.hours.busy.contains(&true),
        !given[2] && kitchen.stands.iter().any(Stand::cold),
    ];
    let basis = if !omitted.contains(&true) {
        super::TOLD
    } else if runs.is_some() {
        super::PARTLY_TOLD
    } else {
        "shares"
    };
    let assumed = kitchen.assumptions(share, omitted, hood_line.is_some(), height_given);
    Ok(Expanded {
        kind: "kitchen",
        by: By::Kitchen {
            limit,
            shares: basis,
        },
        files: vec![
            (format!("{title}.json"), full.clone().into_bytes()),
            ("faces.svg".to_owned(), kitchen.plan(&title).into_bytes()),
        ],
        faces: kitchen.places(aisle),
        assumed,
        quick: Some(full),
        most: Some(kitchen.request(Shares::RATED, &kitchen.hours, prices)?),
    })
}

/// `6 x 5 m, 2.7 m high`: the sizes in mm, and whether the height is given.
fn room(line: &Line) -> Result<([f64; 3], bool), Refused> {
    const WRITE: &str = "6 x 5 m, 2.7 m high";
    let parts = split(line)?;
    known(line, &parts, &["high", "tall", "ceiling"], WRITE)?;
    let (floor, height) = match parts.as_slice() {
        [floor] => (floor, None),
        [floor, height] => (floor, Some(height)),
        _ => {
            return Err(line.refused(
                "a room takes its floor and its height",
                format!("write for example `room {WRITE}`"),
            ));
        }
    };
    let [width, depth] = floor
        .dimensions::<2>()
        .ok_or_else(|| odd(line, floor, WRITE))?;
    let high = match height {
        Some(phrase) => phrase
            .one(Kind::Length)
            .ok_or_else(|| odd(line, phrase, WRITE))?
            .si(),
        None => CEILING,
    };
    for value in [width, depth, high] {
        positive(line, value, "every size of the room")?;
    }
    Ok(([width * 1e3, depth * 1e3, high * 1e3], height.is_some()))
}

/// `bill below 4000 $`
fn limit_of(line: &Line) -> Result<f64, Refused> {
    const WRITE: &str = "bill below 4000 $";
    let parts = split(line)?;
    match parts.as_slice() {
        [phrase] if phrase.says("bill") && !phrase.says("above") => {
            let words = [BELOW, &["bill", "month", "monthly", "month's"]].concat();
            known(line, &parts, &words, WRITE)?;
            let limit = phrase
                .one(Kind::Money)
                .ok_or_else(|| odd(line, phrase, WRITE))?;
            positive(line, limit.si(), "the bill that is allowed")
        }
        _ => Err(line.refused(
            format!(
                "cannot use `{}`: only a limit on the month's bill can be kept",
                line.rest
            ),
            format!("write for example `keep {WRITE}`"),
        )),
    }
}

/// The hood the file names, or the narrowest one along a wall that covers the row under it.
fn hood_of(
    given: Option<&Line>,
    hot: Option<&Line>,
    stands: &[Stand],
    hoods: &[Row],
    room: f64,
) -> Result<Option<Row>, Refused> {
    let Some(hot) = hot else {
        return match given {
            None => Ok(None),
            Some(line) => Err(line.refused(
                "no appliance stands under this hood",
                "name them on a line `under hood`",
            )),
        };
    };
    if let Some(line) = given {
        return find(line, &line.rest, hoods).map(Some);
    }
    let end = stands
        .iter()
        .filter(|stand| stand.under_hood)
        .map(|stand| stand.left + stand.row.size[0])
        .fold(0.0, f64::max);
    let mut along_a_wall: Vec<&Row> = hoods
        .iter()
        .filter(|row| row.id.contains("TYPE1-CANOPY") && row.size[0] <= room)
        .collect();
    along_a_wall.sort_by(|a, b| a.size[0].total_cmp(&b.size[0]));
    along_a_wall
        .iter()
        .find(|row| row.size[0] >= end + IMC_CANOPY_OVERHANG_MM)
        .map(|row| Some((*row).clone()))
        .ok_or_else(|| {
            hot.refused(
                format!(
                    "no hood in the table both fits the room and reaches 152 mm past this row, which ends {:.2} m from \
                     the corner",
                    end * 1e-3
                ),
                "put fewer appliances under the hood, or name one on a line such as `hood 96x48 in wall-mount type I canopy`",
            )
        })
}

impl Kitchen {
    /// The request of `kitchen-run`.
    fn request(&self, shares: Shares, hours: &Hours, prices: Prices) -> Result<String, Refused> {
        let list = |items: Vec<Json>| Json::Array(items);
        let (mut fixtures, mut circuits) = (Vec::new(), Vec::new());
        let (mut open, mut closed) = (Vec::new(), Vec::new());
        let mut gas_w = 0.0;
        for stand in &self.stands {
            // An appliance with a flame and a plug is two in the file, one on the other.
            let both = stand.gas_w > 0.0 && stand.electric_w > 0.0;
            let plug = if both {
                format!("{}-plug", stand.id)
            } else {
                stand.id.clone()
            };
            if stand.gas_w > 0.0 || stand.electric_w <= 0.0 {
                fixtures.push(self.fixture(stand, &stand.id, stand.gas_w, true));
                gas_w += stand.gas_w;
            }
            if stand.electric_w > 0.0
                && let Some((volts, phases, breaker)) = stand.circuit()
            {
                fixtures.push(self.fixture(stand, &plug, stand.electric_w, false));
                circuits.push(object(vec![
                    ("circuit_id", text(&format!("circuit-{plug}"))),
                    ("voltage_v", num(volts)),
                    ("phases", num(phases)),
                    ("breaker_amps", num(breaker)),
                ]));
            }
            let series = |running: &dyn Fn(usize) -> f64| {
                Json::Array((0..DAY).map(|quarter| num(running(quarter))).collect())
            };
            let day = series(&|quarter| {
                if stand.cold() {
                    shares.cold
                } else if hours.busy[quarter] {
                    shares.busy
                } else if hours.open[quarter] {
                    shares.open
                } else {
                    0.0
                }
            });
            for (watts, id) in [(stand.gas_w, &stand.id), (stand.electric_w, &plug)] {
                if watts > 0.0 {
                    open.push((id.clone(), day.clone()));
                    if stand.cold() {
                        closed.push((id.clone(), series(&|_| shares.cold)));
                    }
                }
            }
        }
        let day_type = |days: f64, fixtures: Vec<(String, Json)>| {
            object(vec![
                ("days_per_month", num(days)),
                (
                    "typed_duty",
                    object(vec![
                        ("step_s", num(900.0)),
                        ("fixtures", Json::Object(fixtures.into_iter().collect())),
                    ]),
                ),
            ])
        };
        let mut days = vec![("open", day_type(hours.days.0, open))];
        let shut = MONTH - hours.days.0;
        // What keeps cold also runs on the days without guests.
        if shut > 1e-9 && !closed.is_empty() {
            days.push(("closed", day_type(shut, closed)));
        }
        let mut gas_headers = Vec::new();
        if gas_w > 0.0 {
            gas_headers.push(object(vec![
                ("header_id", text("gas")),
                ("fuel", text("NaturalGas")),
                ("manifold_pressure_pa", num(996.35)),
                ("max_thermal_watts", num(gas_w)),
            ]));
        }
        let hoods = self.hood.iter().map(|hood| {
            object(vec![
                ("hood_id", text("hood")),
                ("hood_type", text("TypeI")),
                (
                    "exhaust_cfm",
                    num(hood.rating("exhaust", "CFM").unwrap_or(0.0)),
                ),
                ("makeup_air_fraction", num(0.85)),
                ("canopy_height_mm", num(1981.0)),
                ("x_min_mm", num(0.0)),
                ("x_max_mm", num(hood.size[0].min(self.room[0]))),
                ("y_min_mm", num((self.room[1] - hood.size[1]).max(0.0))),
                ("y_max_mm", num(self.room[1])),
            ])
        });
        let assembly = object(vec![
            ("schema_version", num(1.0)),
            ("assembly_id", text(&self.id)),
            (
                "shell",
                object(vec![
                    ("width_mm", num(self.room[0])),
                    ("depth_mm", num(self.room[1])),
                    ("ceiling_height_mm", num(self.room[2])),
                    ("wall_u_value_w_m2_k", num(0.52)),
                    ("slab_temp_k", num(293.15)),
                ]),
            ),
            (
                "ambient",
                object(vec![
                    ("t_amb_k", num(297.15)),
                    ("rh_amb", num(0.5)),
                    ("elevation_m", num(0.0)),
                    ("barometric_pressure_pa", num(101_325.0)),
                    (
                        "barometric_provenance",
                        text("standard atmosphere at sea level"),
                    ),
                ]),
            ),
            ("fixtures", list(fixtures)),
            ("hoods", list(hoods.collect())),
            ("circuits", list(circuits)),
            ("gas_headers", list(gas_headers)),
            ("walk_ins", list(Vec::new())),
            ("carriers", list(Vec::new())),
            ("vessels", list(Vec::new())),
            ("batches", list(Vec::new())),
            ("gestures", list(Vec::new())),
        ]);
        let operation = object(vec![
            (
                "schedule",
                object(vec![
                    ("step_s", num(60.0)),
                    ("room_k", num(297.15)),
                    ("site_elevation_m", num(0.0)),
                    ("day_types", object(days)),
                ]),
            ),
            (
                "tariff",
                object(vec![
                    ("currency", text("USD")),
                    ("fixed_per_month", num(0.0)),
                    ("energy_per_kwh", num(prices.energy)),
                    ("demand_per_kw_month", num(prices.peak.unwrap_or(0.0))),
                    ("gas_per_therm", num(prices.gas.unwrap_or(0.0))),
                ]),
            ),
        ]);
        write_canonical_json(&object(vec![
            ("schema", text(KITCHEN_RUN_REQUEST_SCHEMA)),
            ("assembly", assembly),
            ("operation", operation),
        ]))
        .map_err(|why| {
            Refused::new(
                None,
                format!("the kitchen cannot be written: {why:?}"),
                "give every number a usual size",
            )
        })
    }

    fn fixture(&self, stand: &Stand, id: &str, watts: f64, gas: bool) -> Json {
        let [width, depth, height] = stand.row.size;
        let source = match (watts > 0.0, gas) {
            (false, _) => "PassiveInsulated",
            (true, true) => "GasBurner",
            (true, false) if stand.cold() => "CompressorRefrigeration",
            (true, false) if stand.row.id.contains("INDUCTION") => "InductionCoil",
            (true, false) => "ElectricResistance",
        };
        // The place of an appliance is its front left corner as someone in front of it sees it. North,
        // where y is largest, is the back wall: on top, as in the picture.
        let (x, y, front) = if stand.under_hood {
            (stand.left, self.room[1] - depth, "-y")
        } else {
            (stand.left + width, depth, "+y")
        };
        let archetype = if id == stand.id {
            stand.row.id
        } else {
            "ARCH-PLUG-OF-GAS-APPLIANCE"
        };
        let mut fields = vec![
            ("fixture_id", text(id)),
            ("archetype_id", text(archetype)),
            ("heating_source", text(source)),
            ("rated_power_w", num(watts)),
            ("x_mm", num(x)),
            ("y_mm", num(y)),
            ("width_mm", num(width)),
            ("depth_mm", num(depth)),
            ("height_mm", num(height)),
            ("front_facing", text(front)),
            ("matdb_card_digests", object(Vec::new())),
            ("si_parameters", object(Vec::new())),
        ];
        if watts > 0.0 {
            fields.push(if gas {
                ("gas_header_id", text("gas"))
            } else {
                ("circuit_id", text(&format!("circuit-{id}")))
            });
        }
        object(fields)
    }

    /// Where everything stands, and what has to be laid on for it.
    fn places(&self, aisle: f64) -> Vec<Face> {
        let mut places: Vec<Face> = self
            .stands
            .iter()
            .enumerate()
            .map(|(at, stand)| {
                let like = if stand.row.ports == ELECTRIC {
                    "electric, like "
                } else {
                    ""
                };
                place(format!("{} {like}{}", at + 1, stand.row.says), stand.says())
            })
            .collect();
        if let Some(hood) = &self.hood {
            places.push(place(
                "hood".to_owned(),
                format!(
                    "{}, {:.0} x {:.0} mm, {:.0} CFM",
                    hood.says,
                    hood.size[0],
                    hood.size[1],
                    hood.rating("exhaust", "CFM").unwrap_or(0.0)
                ),
            ));
        }
        places.push(place(
            "aisle between the two walls' rows".to_owned(),
            format!("{aisle:.0} mm"),
        ));
        let gas: f64 = self.stands.iter().map(|stand| stand.gas_w).sum();
        let electric: f64 = self.stands.iter().map(|stand| stand.electric_w).sum();
        places.push(place(
            "connected in all".to_owned(),
            format!(
                "{:.1} kW of gas and {:.1} kW of electricity",
                gas * 1e-3,
                electric * 1e-3
            ),
        ));
        places
    }

    fn assumptions(
        &self,
        shares: Shares,
        omitted: [bool; 3],
        hood_given: bool,
        height_given: bool,
    ) -> Vec<Assumed> {
        let tried = |shares: Shares, hours: &Hours, prices: Prices| {
            self.request(shares, hours, prices).map_err(|why| why.what)
        };
        let mut assumed = vec![Assumed {
            what: "the size and power of the appliances",
            value: "those of a usual one of its kind, as listed above".to_owned(),
            source: "assets/kitchens/specs/equipment_dimensions.tsv".to_owned(),
            write: "the nameplate's power after the name: `36 in heavy flat-top griddle at 24 kW`",
            effect: Effect::Said("an appliance's part of the bill goes with its power".to_owned()),
        }];
        if self.stands.iter().any(|stand| stand.row.ports == ELECTRIC) {
            assumed.push(Assumed {
                what: "the size and the plug of an electric appliance that the table has with a flame only",
                value: "the size of the gas one, and 208 V three-phase".to_owned(),
                source: "no sheet of the electric one was read".to_owned(),
                write: "the `fixtures` and `circuits` of the full file",
                effect: Effect::Said("they change the plan and the breaker, and not this bill".to_owned()),
            });
        }
        if omitted.contains(&true) {
            let (what, value) = if omitted == [true; 3] {
                ("how hard they run", shares.says())
            } else {
                let values = [
                    (shares.open, "while open"),
                    (shares.busy, "in the busy hours"),
                    (shares.cold, "day and night for what keeps cold"),
                ];
                let words = values
                    .into_iter()
                    .zip(omitted)
                    .filter(|(_, missing)| *missing)
                    .map(|((share, when), _)| {
                        let percent = crate::cli_output::figure(share * 100.0);
                        format!("{percent} % of the rated power {when}")
                    })
                    .collect::<Vec<_>>();
                (
                    "how hard they run where `runs` does not say",
                    words.join(" and "),
                )
            };
            assumed.push(Assumed {
                what,
                value,
                source: "no measurement: the shares of the example kitchen in \
                         crates/fs-cli/tests/kitchen_capex, and a guess for what keeps cold"
                    .to_owned(),
                write: "`runs 25 %, busy 60 %, cold 40 %`, best from a meter",
                effect: Effect::Try(vec![
                    (
                        "half of it".to_owned(),
                        tried(shares.times(0.5, omitted), &self.hours, self.prices),
                    ),
                    (
                        "twice as much".to_owned(),
                        tried(shares.times(2.0, omitted), &self.hours, self.prices),
                    ),
                ]),
            });
        }
        let mut early = self.hours.clone();
        for quarter in 0..DAY {
            early.open[quarter] |= self.hours.open[(quarter + 4) % DAY];
        }
        assumed.push(Assumed {
            what: "when they are switched on",
            value: "at opening, and off at closing".to_owned(),
            source: "the opening hours".to_owned(),
            write: "earlier hours on the line `open`",
            effect: Effect::Try(vec![(
                "on an hour earlier".to_owned(),
                tried(shares, &early, self.prices),
            )]),
        });
        if !self.hours.days.1 {
            assumed.push(Assumed {
                what: "how many days it is open",
                value: "every day, 30.4 days a month".to_owned(),
                source: "a year of 365 days".to_owned(),
                write: "`open 11:00 to 22:00, 26 days a month`",
                effect: Effect::Try(vec![(
                    "26 days".to_owned(),
                    tried(
                        shares,
                        &Hours {
                            days: (26.0, true),
                            ..self.hours.clone()
                        },
                        self.prices,
                    ),
                )]),
            });
        }
        if self.prices.peak.is_none() {
            assumed.push(Assumed {
                what: "a charge for the highest quarter of an hour",
                value: "none".to_owned(),
                source: "the line `price` gives none".to_owned(),
                write: "`price 0.14 $/kWh, 18 $/kW`",
                effect: Effect::Try(vec![(
                    "at 10 $/kW".to_owned(),
                    tried(
                        shares,
                        &self.hours,
                        Prices {
                            peak: Some(10.0),
                            ..self.prices
                        },
                    ),
                )]),
            });
        }
        if self.hood.is_some() && !hood_given {
            assumed.push(Assumed {
                what: "the hood",
                value: "the narrowest one along a wall that reaches 152 mm past the row".to_owned(),
                source: "the equipment table, and IMC 507.4.1 for the 152 mm".to_owned(),
                write: "`hood 144x48 in type I canopy`",
                effect: Effect::Said("it changes the plan and not this bill".to_owned()),
            });
        }
        assumed.push(Assumed {
            what: "circuits and gas pipe",
            value:
                "a breaker for each appliance, the smallest that carries it for hours, and a pipe \
                    that carries all burners at once"
                    .to_owned(),
            source: "NEC 210.20 and 240.6(A)".to_owned(),
            write: "the `circuits` and `gas_headers` of the full file",
            effect: Effect::Said("they change no number of the bill".to_owned()),
        });
        assumed.push(Assumed {
            what: "what else is on the bill",
            value: "nothing: no hood fan, make-up air, hot water, light, air conditioning, fixed charge or tax"
                .to_owned(),
            source: "the short form does not ask for them".to_owned(),
            write: "`ventilation` and `fixed_per_month` in the full file",
            effect: Effect::Said("a real bill is higher".to_owned()),
        });
        let height = if height_given {
            ""
        } else {
            ", a ceiling at 2.7 m"
        };
        assumed.push(Assumed {
            what: "the room's air and walls",
            value: format!("24 C and 50 % humidity at sea level{height}, walls of 0.52 W/m2K"),
            source: "the example kitchen in crates/fs-cli/tests/kitchen_capex".to_owned(),
            write: "`ambient` and `shell` in the full file",
            effect: Effect::Said("no number of this answer uses them".to_owned()),
        });
        assumed
    }

    /// The kitchen from above, the back wall on top.
    fn plan(&self, title: &str) -> String {
        const FLAME: &str = "#f47230";
        const PLUG: &str = "#257de0";
        const COLD: &str = "#00b894";
        const NONE: &str = "#c9c9c4";
        let scale = 640.0 / self.room[0];
        let (left, top) = (30.0, 50.0);
        let bottom = top + self.room[1] * scale;
        let keys = [
            (FLAME, "gas"),
            (PLUG, "electricity"),
            (COLD, "keeps cold"),
            (NONE, "no power"),
        ];
        let height = bottom + 50.0 + 20.0 * self.stands.len() as f64;
        let title = escape(title);
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 700 {height:.0}\" \
             font-family=\"system-ui, sans-serif\" font-size=\"13\" fill=\"#191919\">\
             <rect width=\"700\" height=\"{height:.0}\" fill=\"#ffffff\"/><title>{title}</title>\
             <text x=\"30\" y=\"30\" font-size=\"16\" font-weight=\"600\">{title}</text>\
             <rect x=\"{left}\" y=\"{top}\" width=\"640\" height=\"{:.1}\" fill=\"#f7f7f5\" stroke=\"#191919\" \
             stroke-width=\"2\"/>",
            bottom - top
        );
        for (at, stand) in self.stands.iter().enumerate() {
            let [width, depth, _] = stand.row.size;
            let x = left + stand.left * scale;
            let y = if stand.under_hood {
                top
            } else {
                bottom - depth * scale
            };
            let fill = if stand.gas_w > 0.0 {
                FLAME
            } else if stand.electric_w <= 0.0 {
                NONE
            } else if stand.cold() {
                COLD
            } else {
                PLUG
            };
            let (width, depth) = (width * scale, depth * scale);
            let _ = write!(
                svg,
                "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{width:.1}\" height=\"{depth:.1}\" fill=\"{fill}\"/>\
                 <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-weight=\"600\">{}</text>\
                 <text x=\"30\" y=\"{:.1}\">{} {}</text>",
                x + width / 2.0,
                y + depth / 2.0 + 4.0,
                at + 1,
                bottom + 55.0 + 20.0 * at as f64,
                at + 1,
                escape(stand.row.says)
            );
        }
        if let Some(hood) = &self.hood {
            let _ = write!(
                svg,
                "<rect x=\"{left}\" y=\"{top}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"none\" stroke=\"#191919\" \
                 stroke-dasharray=\"6 4\"/><text x=\"{:.1}\" y=\"{:.1}\">edge of the hood</text>",
                hood.size[0].min(self.room[0]) * scale,
                hood.size[1].min(self.room[1]) * scale,
                left + 6.0,
                top + hood.size[1] * scale + 15.0
            );
        }
        for (at, (fill, says)) in keys.iter().enumerate() {
            let x = 30.0 + 150.0 * at as f64;
            let _ = write!(
                svg,
                "<rect x=\"{x}\" y=\"{:.1}\" width=\"12\" height=\"12\" rx=\"3\" fill=\"{fill}\"/>\
                 <text x=\"{}\" y=\"{:.1}\">{says}</text>",
                bottom + 15.0,
                x + 18.0,
                bottom + 26.0
            );
        }
        svg.push_str("</svg>\n");
        svg
    }
}

/// A line of the plan: no area is given for it.
fn place(name: String, says: String) -> Face {
    Face {
        name,
        area_m2: 0.0,
        says,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{KINDS, read};
    use super::*;
    use crate::{CommandOutput, OutputMode};

    const SMALL: &str = "kitchen
  room        6 x 5 m
  under hood  50 lb fryer, 6-burner range
  elsewhere   two-door stainless reach-in, 2 x microwave
  open        11:00 to 22:00, busy 12:00 to 14:00, 26 days a month
  price       0.14 $/kWh, 18 $/kW, 1.35 $/therm
  keep        bill below 2000 $
";

    fn kitchen(text: &str) -> Result<Expanded, Refused> {
        read(Path::new("/nowhere/diner.txt"), text)
    }

    fn request(full: &Expanded) -> JsonValue {
        JsonValue::parse(std::str::from_utf8(&full.files[0].1).unwrap()).unwrap()
    }

    #[test]
    fn appliances_get_the_size_and_power_of_the_table_and_stand_side_by_side() {
        let full = request(&kitchen(SMALL).unwrap());
        let fixtures = full.path(&["assembly", "fixtures"]).unwrap();
        let fixtures = fixtures.as_array().unwrap();
        let of = |at: usize, field: &str| fixtures[at].f64_field(field).unwrap();
        assert_eq!(fixtures.len(), 5);
        assert_eq!(fixtures[0].str_field("fixture_id"), Some("50-lb-fryer-1"));
        assert_eq!(fixtures[4].str_field("fixture_id"), Some("microwave-2"));
        assert_eq!(
            (of(0, "rated_power_w"), of(0, "width_mm")),
            (35_200.0, 394.0)
        );
        assert_eq!(of(1, "rated_power_w"), 61_500.0);
        // The back row's places are its left corners; whoever faces the front row has its left corners
        // on the right.
        assert!((of(0, "x_mm") - (546.4 - 394.0)).abs() < 1e-9);
        assert!((of(1, "x_mm") - (546.4 + 10.0)).abs() < 1e-9);
        assert!(of(0, "y_mm") > 4_000.0);
        assert_eq!(of(2, "y_mm"), 813.0);
        let circuits = full.path(&["assembly", "circuits"]).unwrap();
        let circuits = circuits.as_array().unwrap();
        // 680 W at 120 V are 5.7 A; 3.2 kW at 208 V are 15.4 A, which 80 % of 20 A carry.
        let amps: Vec<f64> = circuits
            .iter()
            .map(|circuit| circuit.f64_field("breaker_amps").unwrap())
            .collect();
        assert_eq!(amps, [15.0, 20.0, 20.0]);
        let gas = full.path(&["assembly", "gas_headers"]).unwrap();
        let gas = gas.as_array().unwrap();
        assert_eq!(gas[0].f64_field("max_thermal_watts"), Some(96_700.0));
    }

    #[test]
    fn the_day_follows_the_hours_and_the_cold_runs_on() {
        let full = request(&kitchen(SMALL).unwrap());
        let duty = |day: &str, id: &str| -> Option<Vec<f64>> {
            let path = [
                "operation",
                "schedule",
                "day_types",
                day,
                "typed_duty",
                "fixtures",
                id,
            ];
            let series = full.path(&path)?.as_array()?;
            Some(series.iter().filter_map(JsonValue::as_f64).collect())
        };
        let fryer = duty("open", "50-lb-fryer-1").unwrap();
        // 9 hours at a quarter, 2 at 60 %.
        assert!((fryer.iter().sum::<f64>() / 4.0 - (9.0 * 0.25 + 2.0 * 0.6)).abs() < 1e-9);
        assert_eq!(
            (fryer[43], fryer[44], fryer[48], fryer[88]),
            (0.0, 0.25, 0.6, 0.0)
        );
        let cold = duty("closed", "two-door-stainless-reach-in-1").unwrap();
        assert!(cold.iter().all(|share| *share == 0.4) && cold.len() == DAY);
        assert!(duty("closed", "50-lb-fryer-1").is_none());
        // Past midnight, and the busy hours of a bar.
        let late = hours(&Line {
            number: 1,
            key: "open".to_owned(),
            rest: "18:00 to 02:00, busy 23:30 to 00:30".to_owned(),
        })
        .unwrap();
        assert_eq!(late.open.iter().filter(|open| **open).count(), 32);
        assert!(late.busy[94] && late.busy[1] && !late.busy[2] && late.open[7] && !late.open[8]);
    }

    #[test]
    fn a_flame_with_a_plug_pays_for_both() {
        let text = SMALL.replace("6-burner range", "double-deck gas convection oven at 30 kW");
        let full = request(&kitchen(&text).unwrap());
        let fixtures = full.path(&["assembly", "fixtures"]).unwrap();
        let fixtures = fixtures.as_array().unwrap();
        let of = |id: &str| {
            fixtures
                .iter()
                .find(|fixture| fixture.str_field("fixture_id") == Some(id))
                .unwrap()
        };
        let oven = "double-deck-gas-convection-oven-1";
        assert_eq!(of(oven).f64_field("rated_power_w"), Some(30_000.0));
        let plug = of(&format!("{oven}-plug"));
        assert_eq!(plug.f64_field("rated_power_w"), Some(1_400.0));
        assert_eq!(plug.str_field("heating_source"), Some("ElectricResistance"));
    }

    #[test]
    fn an_electric_appliance_may_stand_where_the_table_has_a_flame() {
        let text = SMALL.replace("50 lb fryer", "electric 50 lb fryer at 14 kW");
        let short = kitchen(&text).unwrap();
        let full = request(&short);
        let fixture = &full
            .path(&["assembly", "fixtures"])
            .unwrap()
            .as_array()
            .unwrap()[0];
        assert_eq!(
            fixture.str_field("fixture_id"),
            Some("electric-50-lb-fryer-1")
        );
        assert_eq!(
            fixture.str_field("heating_source"),
            Some("ElectricResistance")
        );
        assert_eq!(fixture.f64_field("rated_power_w"), Some(14_000.0));
        assert_eq!(fixture.f64_field("width_mm"), Some(394.0));
        // 14 kW at 208 V three-phase are 38.9 A, which 80 % of 50 A carry.
        let circuit = &full
            .path(&["assembly", "circuits"])
            .unwrap()
            .as_array()
            .unwrap()[0];
        assert_eq!(circuit.f64_field("breaker_amps"), Some(50.0));
        assert!(short.faces[0].name.contains("electric, like 50 lb"));
        assert!(short.assumed.iter().any(|one| one.value.contains("208 V")));
        let refused = kitchen(&SMALL.replace("50 lb fryer", "electric 50 lb fryer")).unwrap_err();
        assert!(refused.what.contains("with a flame only"), "{refused:?}");
        assert!(
            refused.fix.contains("`electric 50 lb fryer at 14 kW`"),
            "{refused:?}"
        );
    }

    #[test]
    fn what_does_not_fit_or_is_not_clear_is_said() {
        for (from, to, line, says, fix) in [
            (
                "50 lb fryer",
                "fryer",
                3,
                "`fryer` fits 3 appliances",
                "50 lb Open-Vat",
            ),
            (
                "50 lb fryer",
                "50 lb frier",
                3,
                "has no `50 lb frier`",
                "Open-Vat",
            ),
            (
                "50 lb fryer",
                "zamboni",
                3,
                "has no `zamboni`",
                "6-burner range",
            ),
            (
                "50 lb fryer",
                "9 x 50 lb fryer",
                3,
                "no hood in the table",
                "fewer",
            ),
            (
                "50 lb fryer",
                "20 x 50 lb fryer",
                3,
                "the room is 6.00 m wide",
                "other line",
            ),
            ("6 x 5 m", "6 x 1.5 m", 2, "meet in the middle", "deeper"),
            (
                "busy 12:00",
                "busy 09:00",
                5,
                "busy while it is closed",
                "open 11:00",
            ),
            (
                "11:00 to",
                "11:05 to",
                5,
                "no quarter of an hour",
                "open 11:00",
            ),
            (
                "  open",
                "  runs 25 %, busy and cold 60 %\n  open",
                5,
                "busy and cold 60 %",
                "busy 60 %, cold 40 %",
            ),
            (", 1.35 $/therm", "", 6, "what gas costs", "$/therm"),
            // Taken as 6 days a month, this kitchen's bill was a quarter of what it is.
            (
                "26 days a month",
                "6 days a week",
                5,
                "days of a week",
                "`26 days a month`",
            ),
            (
                "26 days a month",
                "26 days a month without holidays",
                5,
                "`without` means nothing here",
                "26 days a month",
            ),
            (
                "busy 12:00 to 14:00",
                "closed 14:00 to 16:00",
                5,
                "`closed` means nothing here",
                "busy 12:00",
            ),
            (
                "busy 12:00 to 14:00",
                "busy until 14:00 from 12:00",
                5,
                "not two times of day",
                "busy 12:00",
            ),
            (
                "busy 12:00 to 14:00",
                "busy 12:00 to 14:00, busy 13:00 to 15:00",
                5,
                "repeats part of the same schedule",
                "busy 12:00",
            ),
            ("$/kW,", "$/kW a year,", 6, "`year`", "18 $/kW"),
            (
                "1.35 $/therm",
                "gas 0.05 $/kWh",
                6,
                "cannot read `gas 0.05 $/kWh`",
                "$/therm",
            ),
            (
                "26 days a month",
                "26 days a month, 20 days a month",
                5,
                "`20 days a month` is a second number",
                "26 days a month",
            ),
            (
                "bill below",
                "yearly bill below",
                7,
                "`yearly`",
                "bill below",
            ),
            (
                "bill below 2000 $",
                "peak below 20 kW",
                7,
                "the month's bill",
                "4000 $",
            ),
        ] {
            let refused = kitchen(&SMALL.replace(from, to)).unwrap_err();
            assert!(refused.what.contains(says), "{}", refused.what);
            assert!(refused.fix.contains(fix), "{}", refused.fix);
            assert_eq!(refused.line, Some(line), "{}", refused.what);
        }
    }

    #[test]
    fn the_hood_is_the_narrowest_that_covers_the_row() {
        let hood = |text: &str| {
            let full = request(&kitchen(text).unwrap());
            let hoods = full.path(&["assembly", "hoods"]).unwrap();
            hoods.as_array().unwrap()[0].f64_field("x_max_mm").unwrap()
        };
        // The row ends at 1470 mm.
        assert_eq!(hood(SMALL), 2438.0);
        let long = SMALL.replace("50 lb fryer", "4 x 50 lb fryer");
        assert_eq!(hood(&long), 3658.0);
        let named = SMALL.replace(
            "  elsewhere",
            "  hood  168x48 in type I canopy\n  elsewhere",
        );
        assert_eq!(hood(&named), 4267.0);
    }

    #[test]
    fn everything_left_open_is_listed_and_what_is_said_is_not() {
        let what = |text: &str| -> Vec<&'static str> {
            kitchen(text)
                .unwrap()
                .assumed
                .iter()
                .map(|a| a.what)
                .collect()
        };
        let listed = what(SMALL);
        assert!(listed.contains(&"how hard they run") && listed.contains(&"the hood"));
        assert!(!listed.contains(&"how many days it is open"));
        let other = SMALL
            .replace(", 26 days a month", "")
            .replace(", 18 $/kW", "")
            .replace("  open", "  runs 30 %\n  open");
        let listed = what(&other);
        assert!(!listed.contains(&"how hard they run"));
        assert!(listed.contains(&"how many days it is open"));
        assert!(listed.contains(&"a charge for the highest quarter of an hour"));
        // Each value that is tried has a full file of its own.
        let full = kitchen(&other).unwrap();
        let missing = full
            .assumed
            .iter()
            .find(|a| a.what.contains("where `runs`"))
            .unwrap();
        assert_eq!(
            missing.value,
            "60 % of the rated power in the busy hours and 40 % of the rated power day and night for what keeps cold"
        );
        let Effect::Try(changes) = &missing.effect else {
            panic!("missing power trials")
        };
        for ((_, file), busy) in changes.iter().zip([0.3, 1.0]) {
            let trial = JsonValue::parse(file.as_ref().unwrap()).unwrap();
            let fryer = trial
                .path(&[
                    "operation",
                    "schedule",
                    "day_types",
                    "open",
                    "typed_duty",
                    "fixtures",
                    "50-lb-fryer-1",
                ])
                .unwrap()
                .as_array()
                .unwrap();
            assert_eq!(fryer[44].as_f64(), Some(0.3));
            assert_eq!(fryer[48].as_f64(), Some(busy));
        }
        let all = SMALL.replace("  open", "  runs 25 %, busy 60 %, cold 40 %\n  open");
        assert!(!what(&all).iter().any(|what| what.contains("how hard")));
        assert!(full.tries() >= 3);
        for assumed in &full.assumed {
            if let Effect::Try(others) = &assumed.effect {
                for (label, text) in others {
                    assert_ne!(Some(text.as_ref().unwrap()), full.quick.as_ref(), "{label}");
                }
            }
        }
    }

    #[test]
    fn the_bill_the_tries_and_the_findings_are_said() {
        let full = kitchen(SMALL).unwrap();
        let report = |bill: f64| {
            JsonValue::parse(&format!(
                "{{\"bill\":{{\"month\":{{\"total_cost\":{bill:?}}},\"lines\":[{{\"amount\":611.843,\"line\":\"Gas\",\
                 \"quantity\":453.217,\"rate\":1.35,\"unit\":\"therm\"}},{{\"amount\":0,\"line\":\"Fixed charges\",\
                 \"quantity\":1,\"rate\":0,\"unit\":\"month\"}}]}},\"flags\":[{{\"code\":\"IMC_CANOPY_OVERHANG_SHORT\",\
                 \"subject\":\"hood|50-lb-fryer-1|y_max\"}}]}}"
            ))
            .unwrap()
        };
        let mut solved = 0;
        let most = full.most.clone().unwrap();
        let mut solve = |text: &str| {
            solved += 1;
            assert!(text.contains("frankensim.kitchen_run_request.v1"));
            Ok(report(match solved {
                1 => 1_563.281,
                _ if text == most => 1_900.0,
                _ => 1_063.281,
            }))
        };
        let out = super::super::report(
            Path::new("diner.txt"),
            &full,
            &report(1_563.281),
            &mut solve,
            CommandOutput {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
            },
            OutputMode::Text,
        );
        for says in [
            "plan of the kitchen, drawn in diner-full/faces.svg",
            "the month's bill is 1563 $, and it has to stay below 2000 $: not decided, 437 $ are left, and nobody \
             measured how hard the appliances run; at full rated power whenever they are on they would make 1900 $, \
             so the answer is yes unless the rest of a real bill (hood fan, hot water, light, air conditioning, fixed \
             charge, tax) takes more than 100 $",
            "Gas: 453 therm at 1.35 $ make 612 $",
            "found: the hood does not reach 152 mm past `50-lb-fryer-1` (IMC 507.4.1)",
            "half of it: -500 $",
        ] {
            assert!(out.stdout.contains(says), "no `{says}` in {}", out.stdout);
        }
        assert!(!out.stdout.contains("Fixed charges"));
        for (runs, says) in [
            (
                "runs 30 %",
                "437 $ are left, and the bill uses assumptions for the power shares missing from `runs`",
            ),
            (
                "runs 25 %, busy 60 %, cold 40 %",
                "437 $ are left, and it rests on how hard the line `runs` says the appliances run",
            ),
        ] {
            let full = kitchen(&SMALL.replace("  open", &format!("  {runs}\n  open"))).unwrap();
            let answer = super::super::Answer::read(&report(1_563.281), full.by).unwrap();
            let words = super::super::in_words(&answer, &full.assumed);
            assert!(words.contains(says), "{words}");
        }
    }

    #[test]
    fn the_template_is_a_kitchen() {
        let (_, text) = KINDS.iter().find(|(kind, _)| *kind == "kitchen").unwrap();
        let full = kitchen(text).unwrap();
        assert!(full.faces.len() > 6);
    }
}
