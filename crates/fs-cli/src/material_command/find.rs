//! `material find`: the cards that keep a property above or below a limit at one temperature.
//!
//! Each card is asked by the evaluator that binds a card to a run, under the conditions its own source fixes. Nothing is
//! extrapolated: a value published near the asked temperature is shown with the temperature it was published for. A card
//! that leaves a condition open is named and not evaluated.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use fs_matdb::{
    ClaimId, ClaimSet, ProductVariation, PropertyClaim, PropertySample, QueryPoint,
    canonical_property_name,
};
use fs_matdb_store::CatalogPack;
use fs_project::{ClaimConditions, TEMPERATURE_AXIS, conditions_text};
use fs_qty::parse::{ParseError, parse_qty};
use fs_qty::{Dims, QtyAny, Temperature};

use crate::cli_output::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, amount, escape_text, exit, figure,
    push_json_string, refusal,
};
use crate::{beside, discover};

const EXAMPLE: &str = "frankensim material find thermal-conductivity above \"100 W/m/K\" density below \"3000 kg/m^3\" at 300K";
/// 20 C, when the reader names no temperature [K].
const ROOM: f64 = 293.15;
/// The most names offered for a word nobody knows, and the most cards named in one line of text.
const MOST_NAMED: usize = 8;
const NO_CLAIM: &str = "published values of these cards only; a value holds at the temperature and under the conditions beside it, and the list recommends nothing";

/// How far from the asked temperature a value may have been published and still be shown, with its own temperature [K].
/// Sources give "room temperature" as anything from 293 to 300 K. In the cold a few kelvin change a property by far more,
/// so the distance shrinks with the temperature.
fn near(kelvin: f64) -> f64 {
    (kelvin / 30.0).min(10.0)
}

/// The unit the reader wrote. The answers are given in it.
struct Unit {
    words: String,
    dims: Dims,
    zero: f64,
    one: f64,
}

/// One property and the limits it has to keep, in SI units.
struct Wanted {
    name: String,
    words: String,
    above: Option<f64>,
    below: Option<f64>,
    unit: Option<Unit>,
}

impl Wanted {
    fn keeps(&self, value: f64) -> bool {
        self.above.is_none_or(|limit| value >= limit)
            && self.below.is_none_or(|limit| value <= limit)
    }

    /// Whether a part may miss a limit that its published value keeps, by the published uncertainty or by the published
    /// spread from part to part.
    fn may_miss(&self, sample: &PropertySample) -> bool {
        stated_range(sample).is_some_and(|(low, high)| !self.keeps(low) || !self.keeps(high))
    }

    /// Whether large values come first: they do unless the reader only asked for small ones.
    fn large_first(&self) -> bool {
        self.above.is_some() || self.below.is_none()
    }

    /// A value and its unit as the reader wrote it, or in SI units.
    fn shown(&self, value: f64, dims: Dims) -> (f64, String) {
        match &self.unit {
            Some(unit) => ((value - unit.zero) / unit.one, unit.words.clone()),
            None => (value, dims.unit_string()),
        }
    }
}

struct Request {
    wanted: Vec<Wanted>,
    kelvin: f64,
    folder: Option<PathBuf>,
}

/// One value of a card that keeps the limits.
#[derive(Clone)]
struct Kept {
    sample: PropertySample,
    /// The temperature it holds at [K], when its source names one.
    at: Option<f64>,
    conditions: Vec<(String, QtyAny)>,
}

struct Card {
    name: String,
    path: PathBuf,
    family: &'static str,
    state: String,
    /// One value for each wanted property, under conditions that agree, and how many more of the card's values keep it.
    values: Vec<(Kept, usize)>,
}

/// What the cards say about one wanted property.
#[derive(Default)]
struct Known {
    found: bool,
    in_unit: bool,
    kept_in: Option<Dims>,
    offered: BTreeSet<String>,
}

#[derive(Default)]
struct Search {
    asked: usize,
    answered: usize,
    found: Vec<Card>,
    /// A card that needs a condition with a range, and the condition in words.
    open: Vec<(String, String)>,
    /// Cards whose values keep every limit, but only under conditions that contradict each other.
    apart: Vec<String>,
    unreadable: Vec<PathBuf>,
    known: Vec<Known>,
}

pub(super) fn run(words: &[String], mode: OutputMode) -> CommandOutput {
    let refuse = |status: u8, code: &'static str, message: String, fix: String| {
        let diagnostic = Diagnostic::new("material", code, message, fix);
        refusal(mode, status, &diagnostic, None)
    };
    let request = match read(words) {
        Ok(request) => request,
        Err(message) => {
            let fix = format!("write a property and its limit, for example: {EXAMPLE}");
            return refuse(exit::USAGE, "cli-material-find-usage", message, fix);
        }
    };
    let paths = match &request.folder {
        Some(folder) => beside::catalog_files([folder.clone()]),
        None => beside::searched_packs(),
    };
    let search = Search::over(&paths, &request);
    if search.asked == 0 {
        let place = request.folder.as_ref().map_or_else(
            || {
                "in `materials` or `catalog`, beside the program or in the working directory"
                    .to_owned()
            },
            |folder| format!("in `{}`", folder.display()),
        );
        return refuse(
            exit::INPUT,
            "cli-material-find-empty",
            format!("no material card found {place}"),
            "put the `catalog` folder of a release beside the program, or name a folder of cards: `in <folder>`".to_owned(),
        );
    }
    for (wanted, known) in request.wanted.iter().zip(&search.known) {
        if !known.found {
            // The plainest names first.
            let mut offered: Vec<&str> = known.offered.iter().map(String::as_str).collect();
            offered.sort_by_key(|name| name.len());
            offered.truncate(MOST_NAMED);
            let fix = if offered.is_empty() {
                "`frankensim material check <card>` lists the properties a card has".to_owned()
            } else {
                format!("the cards have: {}", offered.join(", "))
            };
            let message = format!("no card here has a property called `{}`", wanted.name);
            return refuse(exit::INPUT, "cli-material-find-property", message, fix);
        }
        if let (false, Some(dims), Some(unit)) = (known.in_unit, known.kept_in, &wanted.unit) {
            return refuse(
                exit::INPUT,
                "cli-material-find-unit",
                format!("`{}` is no unit of {}", unit.words, wanted.name),
                format!(
                    "the cards keep it in {}; write the limit in such a unit",
                    dims.unit_string()
                ),
            );
        }
    }
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout: match mode {
            OutputMode::Text => search.text(&request),
            OutputMode::Json => search.json(&request),
        },
        stderr: String::new(),
    }
}

/// `<property> [above <value>] [below <value>] ... [at <temperature>] [in <folder>]`
fn read(words: &[String]) -> Result<Request, String> {
    let mut wanted: Vec<Wanted> = Vec::new();
    let mut kelvin = None;
    let mut folder = None;
    let mut rest = words.iter();
    while let Some(word) = rest.next() {
        let mut next = |what: &str| {
            rest.next()
                .ok_or_else(|| format!("`{word}` needs {what} after it"))
        };
        match word.as_str() {
            "at" => {
                let at = temperature(next("a temperature, such as `300K`,")?)?;
                if kelvin.replace(at).is_some() {
                    return Err("two temperatures are named; one search has one".to_owned());
                }
            }
            "in" => {
                if folder.replace(PathBuf::from(next("a folder")?)).is_some() {
                    return Err("two folders are named; one search reads one".to_owned());
                }
            }
            side @ ("above" | "below") => {
                let text = next("a value with its unit, such as `\"100 W/m/K\"`,")?;
                let (limit, unit) = measured(text)?;
                let last = wanted
                    .last_mut()
                    .ok_or_else(|| format!("`{side} {text}` comes before any property"))?;
                if last
                    .unit
                    .as_ref()
                    .is_some_and(|known| known.dims != unit.dims)
                {
                    return Err(format!(
                        "the two limits of {} have different units",
                        last.name
                    ));
                }
                let slot = if side == "above" {
                    &mut last.above
                } else {
                    &mut last.below
                };
                if slot.replace(limit).is_some() {
                    return Err(format!("{} has two limits `{side}`", last.name));
                }
                let _ = write!(last.words, " {side} {text}");
                last.unit.get_or_insert(unit);
            }
            name if name.starts_with('-') => return Err(format!("`{name}` is not known here")),
            name => {
                let name = name.trim().replace([' ', '_'], "-");
                let same = |known: &Wanted| {
                    canonical_property_name(&known.name) == canonical_property_name(&name)
                };
                if wanted.iter().any(same) {
                    return Err(format!(
                        "{name} is named twice; give both limits after one name"
                    ));
                }
                wanted.push(Wanted {
                    words: name.clone(),
                    name,
                    above: None,
                    below: None,
                    unit: None,
                });
            }
        }
    }
    if wanted.is_empty() {
        return Err("no property is named".to_owned());
    }
    if let Some(none) = wanted
        .iter()
        .find(|one| matches!((one.above, one.below), (Some(low), Some(high)) if low > high))
    {
        return Err(format!("nothing can be {}", none.words));
    }
    Ok(Request {
        wanted,
        kelvin: kelvin.unwrap_or(ROOM),
        folder,
    })
}

/// `W/(m K)` as the unit parser wants it: `W/m/K`.
fn flat(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut under = false;
    for character in text.trim().chars() {
        match character {
            '(' if out.ends_with('/') => under = true,
            ')' if under => under = false,
            ' ' | '*' | '·' if under => out.push('/'),
            '²' => out.push('2'),
            '³' => out.push('3'),
            other => out.push(other),
        }
    }
    out
}

/// A value in SI units, and the unit it was written in.
fn measured(text: &str) -> Result<(f64, Unit), String> {
    let plain = flat(text);
    let wrong = |error: ParseError| format!("`{text}` cannot be read: {}", error.help);
    let quantity = parse_qty(&plain).map_err(wrong)?;
    let number = (1..=plain.len())
        .rev()
        .find(|&end| plain.is_char_boundary(end) && plain[..end].trim_end().parse::<f64>().is_ok())
        .unwrap_or(0);
    let words = plain[number..].trim().to_owned();
    let of = |count: &str| parse_qty(&format!("{count}{words}")).map(|quantity| quantity.value);
    let zero = of("0").map_err(wrong)?;
    let one = of("1").map_err(wrong)? - zero;
    Ok((
        quantity.value,
        Unit {
            words,
            dims: quantity.dims,
            zero,
            one,
        },
    ))
}

/// A value of this kind in SI units, such as `2700 kg/m^3`.
pub(crate) fn si(text: &str, dims: Dims) -> Result<f64, String> {
    match measured(text)? {
        (value, unit) if unit.dims == dims => Ok(value),
        _ => Err(format!("`{text}` is not in {}", dims.unit_string())),
    }
}

/// `300K`, `27C` or `27 °C`, in kelvin.
fn temperature(text: &str) -> Result<f64, String> {
    let plain = text.trim().replace('°', "deg");
    let plain = match plain.strip_suffix('C') {
        Some(number) if !number.ends_with("deg") => format!("{number}degC"),
        _ => plain,
    };
    match measured(&plain) {
        Ok((kelvin, unit)) if unit.dims == Temperature::DIMS && kelvin > 0.0 => Ok(kelvin),
        _ => Err(format!(
            "`{text}` is no temperature; write it as `300K` or `27C`"
        )),
    }
}

impl Search {
    fn over(paths: &[PathBuf], request: &Request) -> Self {
        let mut search = Self {
            known: request.wanted.iter().map(|_| Known::default()).collect(),
            ..Self::default()
        };
        let mut seen = BTreeSet::new();
        for path in paths {
            let Ok(pack) = discover::read_pack(path) else {
                search.unreadable.push(path.clone());
                continue;
            };
            let state = match &pack {
                CatalogPack::MaterialCard(card) => card.card().id().to_string(),
                CatalogPack::Properties(_) => pack.pack_id().to_owned(),
                _ => continue,
            };
            let Some(claims) = pack.claims_pack() else {
                continue;
            };
            if seen.insert(pack.content_hash()) {
                search.asked += 1;
                search.ask(path, pack.kind().as_str(), state, claims.claims(), request);
            }
        }
        let large_first = request.wanted[0].large_first();
        search.found.sort_by(|a, b| {
            order(&a.values[0].0, &b.values[0].0, large_first).then_with(|| a.name.cmp(&b.name))
        });
        search
    }

    fn ask(
        &mut self,
        path: &Path,
        family: &'static str,
        state: String,
        claims: &ClaimSet,
        request: &Request,
    ) {
        let name = path
            .file_stem()
            .map_or_else(|| state.clone(), |stem| stem.to_string_lossy().into_owned());
        let mut kept: Vec<Vec<Kept>> = Vec::with_capacity(request.wanted.len());
        let mut answered = true;
        let mut missed = false;
        let mut open = None;
        for (wanted, known) in request.wanted.iter().zip(&mut self.known) {
            known.look(claims, wanted);
            let mut values = Vec::new();
            let mut any = false;
            let mut waits = false;
            let asks = fs_project::claim_conditions(claims, &wanted.name);
            for ((id, claim), asks) in claims.claims_for(&wanted.name).into_iter().zip(asks) {
                let dims = claim.value.dims();
                if wanted.unit.as_ref().is_some_and(|unit| unit.dims != dims) {
                    continue;
                }
                if let Some((_, words)) = asks.open.first() {
                    waits = true;
                    open.get_or_insert_with(|| words.clone());
                    continue;
                }
                let Some((sample, at)) = value(claims, id, claim, &asks, request.kelvin) else {
                    continue;
                };
                any = true;
                if !wanted.keeps(sample.value) {
                    continue;
                }
                values.push(Kept {
                    sample,
                    at,
                    conditions: asks.only,
                });
            }
            values.sort_by(|a, b| order(a, b, wanted.large_first()));
            answered &= any;
            missed |= values.is_empty() && !waits;
            kept.push(values);
        }
        self.answered += usize::from(answered);
        if missed {
            return;
        }
        if kept.iter().any(Vec::is_empty) {
            self.open.extend(open.map(|words| (name, words)));
            return;
        }
        match together(&kept) {
            Some(values) => {
                let more = kept.iter().map(|values| values.len() - 1);
                self.found.push(Card {
                    name,
                    path: path.to_path_buf(),
                    family,
                    state,
                    values: values.into_iter().zip(more).collect(),
                });
            }
            None => self.apart.push(name),
        }
    }
}

impl Known {
    /// Remember whether the property exists, in which unit, and which published names its words could mean.
    fn look(&mut self, claims: &ClaimSet, wanted: &Wanted) {
        for (_, claim) in claims.claims_for(&wanted.name) {
            let dims = claim.value.dims();
            self.found = true;
            self.kept_in.get_or_insert(dims);
            self.in_unit |= wanted.unit.as_ref().is_none_or(|unit| unit.dims == dims);
        }
        if !self.found {
            for (_, claim) in claims.claims_ordered() {
                let published = claim.key.name().replace('_', "-");
                let has = |word: &str| published.split('-').any(|known| known == word);
                if wanted.name.split('-').all(has) {
                    self.offered.insert(published);
                }
            }
        }
    }
}

fn order(a: &Kept, b: &Kept, large_first: bool) -> std::cmp::Ordering {
    let order = a.sample.value.total_cmp(&b.sample.value);
    if large_first { order.reverse() } else { order }
}

/// One value of each property under conditions that do not contradict each other, the best first value that has them.
fn together(kept: &[Vec<Kept>]) -> Option<Vec<Kept>> {
    let (first, rest) = kept.split_first()?;
    first.iter().find_map(|start| {
        let mut chosen = vec![start.clone()];
        let mut fixed: BTreeMap<&str, u64> = BTreeMap::new();
        fixed.extend(bits(start));
        for values in rest {
            let fits = |value: &&Kept| {
                bits(value).all(|(axis, at)| fixed.get(axis).is_none_or(|known| *known == at))
            };
            let next = values.iter().find(fits)?;
            fixed.extend(bits(next));
            chosen.push(next.clone());
        }
        Some(chosen)
    })
}

fn bits(value: &Kept) -> impl Iterator<Item = (&str, u64)> {
    value
        .conditions
        .iter()
        .map(|(axis, at)| (axis.as_str(), at.value.to_bits()))
}

/// What one claim says at this temperature, or at the nearest one it covers, and that temperature.
fn value(
    claims: &ClaimSet,
    id: ClaimId,
    claim: &PropertyClaim,
    asks: &ClaimConditions,
    kelvin: f64,
) -> Option<(PropertySample, Option<f64>)> {
    // A source that names no temperature is taken to mean a room, so it says nothing about the cold or the heat.
    let at = asks
        .covers
        .map_or(ROOM, |(low, high)| kelvin.max(low).min(high));
    if (at - kelvin).abs() > near(kelvin) {
        return None;
    }
    let query =
        fs_project::material_query("the card", claims, claim.key.name(), Some(id), &asks.only);
    let point = match query {
        Ok(Some(query)) => query.at(at).ok()?,
        Ok(None) => QueryPoint::new().with(TEMPERATURE_AXIS, at).ok()?,
        // The source gives no temperature. Its other conditions are the whole question.
        Err(_) if asks.covers.is_none() => {
            let kinds = claim.validity.axis_quantities();
            let mut point = QueryPoint::new();
            for (axis, fixed) in &asks.only {
                point = match kinds.get(axis) {
                    Some(kind) => point.with_quantity(axis.as_str(), *kind, fixed.value),
                    None => point.with(axis.as_str(), fixed.value),
                }
                .ok()?;
            }
            point
        }
        Err(_) => return None,
    };
    let answer = claims.query_pinned_typed(&claim.key, &point, id).ok()?;
    Some((answer.evidence.value, asks.covers.map(|_| at)))
}

/// What a card says about one property in a room: each value, and in words the conditions its source fixes. A value that waits
/// for a condition is left out.
pub(crate) fn in_a_room(
    claims: &ClaimSet,
    name: &str,
    dims: Dims,
) -> Vec<(PropertySample, String)> {
    let asks = fs_project::claim_conditions(claims, name);
    let claims_for = claims.claims_for(name).into_iter().zip(asks);
    claims_for
        .filter(|((_, claim), asks)| claim.value.dims() == dims && asks.open.is_empty())
        .filter_map(|((id, claim), asks)| {
            let (sample, _) = value(claims, id, claim, &asks, ROOM)?;
            Some((sample, conditions_text(&asks.only)))
        })
        .collect()
}

/// The lowest and the highest value that a source allows for: by its uncertainty, and by the spread from part to part.
pub(crate) fn stated_range(sample: &PropertySample) -> Option<(f64, f64)> {
    let spread = &sample.product_variation;
    let half = sample.uncertainty.half_width_at(sample.value);
    [half, spread.tolerance]
        .into_iter()
        .flatten()
        .flat_map(|width| [sample.value - width, sample.value + width])
        .chain([spread.minimum, spread.maximum].into_iter().flatten())
        .fold(None, |range, end| {
            let (low, high) = range.unwrap_or((sample.value, sample.value));
            Some((low.min(end), high.max(end)))
        })
}

/// `a, b and 3 more`
pub(super) fn named(names: &[String]) -> String {
    let first = names[..names.len().min(MOST_NAMED)].join(", ");
    match names.len().saturating_sub(MOST_NAMED) {
        0 => first,
        more => format!("{first} and {more} more"),
    }
}

impl Search {
    fn answer(&self, request: &Request) -> String {
        let wanted: Vec<&str> = request
            .wanted
            .iter()
            .map(|one| one.words.as_str())
            .collect();
        format!(
            "{} of {} cards have {} at {} K",
            self.found.len(),
            self.asked,
            wanted.join(" and "),
            request.kelvin
        )
    }

    fn text(&self, request: &Request) -> String {
        let mut out = String::from("status=ok\ncommand=material\n");
        let _ = writeln!(out, "answer={}", escape_text(&self.answer(request)));
        let _ = writeln!(
            out,
            "answered={} cards give every one of these properties within {} K of that temperature; a value without a temperature counts as one of a room",
            self.answered,
            figure(near(request.kelvin))
        );
        for card in &self.found {
            let _ = writeln!(out, "\ncard={}", escape_text(&card.name));
            let _ = writeln!(out, "state={}", escape_text(&card.state));
            for (wanted, (kept, more)) in request.wanted.iter().zip(&card.values) {
                let _ = writeln!(
                    out,
                    "{}={}",
                    escape_text(&wanted.name),
                    escape_text(&line(wanted, kept, *more))
                );
            }
        }
        out.push('\n');
        if !self.open.is_empty() {
            let (card, words) = &self.open[0];
            let names: Vec<String> = self.open.iter().map(|(name, _)| name.clone()).collect();
            let _ = writeln!(
                out,
                "needs_a_condition={} ({card}: {words}). `frankensim discover` asks a card under conditions you choose.",
                escape_text(&named(&names))
            );
        }
        if !self.apart.is_empty() {
            let _ = writeln!(
                out,
                "only_under_different_conditions={}",
                escape_text(&named(&self.apart))
            );
        }
        if !self.unreadable.is_empty() {
            let paths: Vec<String> = self
                .unreadable
                .iter()
                .map(|path| path.display().to_string())
                .collect();
            let _ = writeln!(out, "unreadable={}", escape_text(&named(&paths)));
        }
        if let Some(best) = self.found.first() {
            let _ = writeln!(
                out,
                "whole_card=frankensim material check {}",
                escape_text(&best.path.display().to_string())
            );
        }
        let _ = writeln!(out, "no_claim={NO_CLAIM}");
        out
    }

    fn json(&self, request: &Request) -> String {
        let mut out = String::from("{\"schema\":");
        push_json_string(&mut out, RESULT_SCHEMA);
        out.push_str(",\"command\":\"material\",\"status\":\"ok\",\"answer\":");
        push_json_string(&mut out, &self.answer(request));
        let _ = write!(
            out,
            ",\"temperature_k\":{:?},\"asked\":{},\"answered\":{},\"cards\":[",
            request.kelvin, self.asked, self.answered
        );
        for (i, card) in self.found.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str("{\"card\":");
            push_json_string(&mut out, &card.name);
            out.push_str(",\"file\":");
            push_json_string(&mut out, &card.path.display().to_string());
            let _ = write!(out, ",\"family\":\"{}\",\"state\":", card.family);
            push_json_string(&mut out, &card.state);
            out.push_str(",\"properties\":[");
            for (j, (wanted, (kept, more))) in request.wanted.iter().zip(&card.values).enumerate() {
                if j != 0 {
                    out.push(',');
                }
                push_value(&mut out, wanted, kept, *more);
            }
            out.push_str("]}");
        }
        out.push_str("],\"needs_a_condition\":[");
        for (i, (card, words)) in self.open.iter().enumerate() {
            out.push_str(if i == 0 { "{\"card\":" } else { ",{\"card\":" });
            push_json_string(&mut out, card);
            out.push_str(",\"condition\":");
            push_json_string(&mut out, words);
            out.push('}');
        }
        out.push_str("],\"only_under_different_conditions\":[");
        for (i, card) in self.apart.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            push_json_string(&mut out, card);
        }
        out.push_str("],\"unreadable\":[");
        for (i, path) in self.unreadable.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            push_json_string(&mut out, &path.display().to_string());
        }
        out.push_str("],\"no_claim\":");
        push_json_string(&mut out, NO_CLAIM);
        out.push_str("}\n");
        out
    }
}

/// `152.4 W/m/K at 300 K, +- 5 % ..., with moisture = 0`
fn line(wanted: &Wanted, kept: &Kept, more: usize) -> String {
    let (value, unit) = wanted.shown(kept.sample.value, kept.sample.dims);
    let mut out = amount(value, &unit);
    match kept.at {
        Some(kelvin) => {
            let _ = write!(out, " at {kelvin} K");
        }
        None => out.push_str(", temperature not stated"),
    }
    let _ = write!(out, ", uncertainty {}", uncertainty(wanted, kept));
    let spread = kept.sample.product_variation;
    if spread != ProductVariation::default() {
        let text = super::product_text(spread);
        let _ = write!(out, ", from part to part in SI units: {text}");
    }
    if !kept.conditions.is_empty() {
        let _ = write!(out, ", with {}", conditions_text(&kept.conditions));
    }
    if wanted.may_miss(&kept.sample) {
        out.push_str("; a part may miss the limit");
    }
    if more > 0 {
        let _ = write!(out, "; {more} more of this card's values keep the limit");
    }
    out
}

fn uncertainty(wanted: &Wanted, kept: &Kept) -> String {
    let model = &kept.sample.uncertainty;
    let Some(half) = model.half_width_at(kept.sample.value) else {
        return "not stated".to_owned();
    };
    let (half, unit) = match &wanted.unit {
        Some(unit) => (half / unit.one, unit.words.clone()),
        None => (half, kept.sample.dims.unit_string()),
    };
    let level = model.confidence().map_or_else(String::new, |level| {
        format!(" at {} %", figure(100.0 * level))
    });
    format!("+- {}{level}", amount(half, &unit))
}

fn push_value(out: &mut String, wanted: &Wanted, kept: &Kept, more: usize) {
    let sample = &kept.sample;
    let (value, unit) = wanted.shown(sample.value, sample.dims);
    out.push_str("{\"name\":");
    push_json_string(out, &wanted.name);
    let _ = write!(out, ",\"value\":{value:?},\"unit\":");
    push_json_string(out, &unit);
    let _ = write!(out, ",\"value_si\":{:?},\"unit_si\":", sample.value);
    push_json_string(out, &sample.dims.unit_string());
    let number = |value: Option<f64>| value.map_or("null".to_owned(), |value| format!("{value:?}"));
    let _ = write!(
        out,
        ",\"temperature_k\":{},\"half_width_si\":{},\"uncertainty\":",
        number(kept.at),
        number(sample.uncertainty.half_width_at(sample.value))
    );
    push_json_string(out, &super::source_uncertainty(&sample.uncertainty));
    let _ = write!(
        out,
        ",\"product_variation\":{},\"may_miss_the_limit\":{},\"conditions_si\":{{",
        super::product_json(sample.product_variation),
        wanted.may_miss(sample)
    );
    for (i, (axis, at)) in kept.conditions.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        push_json_string(out, axis);
        let _ = write!(out, ":{:?}", at.value);
    }
    let _ = write!(out, "}},\"more_values_that_keep_it\":{more}}}");
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALUMINUM: &str = "aluminum-pure-thermal-nbs-c447";
    const SHEET: &str = "aluminum-2024-t3-nasa-tn-d6448";
    const GOLD: &str = "gold-pure-ho-1972";
    const NYLON: &str = "basf-ultramid-a3k";
    const FOAM: &str = "eps-nist-srm1453-2013";
    const CONCRETE: &str = "concrete-nac-wc045-moreno2019";

    /// Six shipped cards. The first two call the temperature `T`, the next two `temperature`; the foam leaves its density
    /// and its mean temperature open; the concrete names no temperature and has a wet and a dry density.
    fn cards() -> Vec<PathBuf> {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assemblies/packs");
        [ALUMINUM, SHEET, GOLD, NYLON, FOAM, CONCRETE]
            .map(|name| folder.join(format!("{name}.fsmcdpk")))
            .to_vec()
    }

    fn asked(words: &[&str]) -> Result<Request, String> {
        let words: Vec<String> = words.iter().map(|&word| word.to_owned()).collect();
        read(&words)
    }

    fn found(words: &[&str]) -> (Request, Search) {
        let request = asked(words).unwrap();
        let search = Search::over(&cards(), &request);
        assert!(search.unreadable.is_empty(), "{:?}", search.unreadable);
        (request, search)
    }

    fn names(search: &Search) -> Vec<&str> {
        search.found.iter().map(|card| card.name.as_str()).collect()
    }

    #[test]
    fn a_limit_keeps_the_right_cards_whatever_they_call_the_temperature() {
        let (_, metals) = found(&["thermal-conductivity", "above", "100 W/m/K", "at", "300K"]);
        assert_eq!(names(&metals), [GOLD, ALUMINUM, SHEET]);
        assert_eq!((metals.asked, metals.answered), (6, 5));
        let (_, light) = found(&[
            "thermal conductivity",
            "above",
            "100 W/(m K)",
            "density",
            "below",
            "3 g/cm^3",
            "at",
            "27C",
        ]);
        assert_eq!(names(&light), [ALUMINUM, SHEET]);
        // Small values first when the reader asks for small ones.
        let (_, low) = found(&["thermal_conductivity", "below", "130 W/m/K", "at", "300K"]);
        assert_eq!(names(&low), [NYLON, CONCRETE, SHEET]);
        assert_eq!(low.found[1].values[0].0.at, None);
    }

    #[test]
    fn a_value_from_nearby_keeps_its_own_temperature_and_one_from_afar_is_left_out() {
        let words = [
            "thermal-conductivity",
            "above",
            "100 W/m/K",
            "density",
            "at",
            "300K",
        ];
        let (request, near) = found(&words);
        assert_eq!(names(&near), [ALUMINUM, SHEET]);
        assert_eq!(near.found[0].values[0].0.at, Some(293.15));
        assert_eq!(near.found[1].values[0].0.at, Some(300.0));
        let text = near.text(&request);
        assert!(
            text.contains("thermal-conductivity=218 W/m/K at 293.15 K"),
            "{text}"
        );
        assert!(text.contains("density=2700 kg·m^-3 at 293.15 K"), "{text}");
        // At 400 K only the gold card still has a value: its curve reaches from 200 to 1200 K. The concrete names no
        // temperature, which is no statement about 400 K.
        let (_, hot) = found(&["thermal-conductivity", "at", "400K"]);
        assert_eq!(names(&hot), [GOLD]);
        // Below the curve the distance allowed is smaller: 6.5 K at 195 K, 6.4 K at 192 K.
        let (_, cold) = found(&["thermal-conductivity", "at", "195K"]);
        assert_eq!(names(&cold), [GOLD]);
        assert_eq!(cold.found[0].values[0].0.at, Some(200.0));
        let (_, colder) = found(&["thermal-conductivity", "at", "192K"]);
        assert!(colder.found.is_empty());
    }

    #[test]
    fn a_part_that_may_miss_the_limit_is_said() {
        // 317 W/(m K) at 300 K, known to 5 %.
        let (request, close) = found(&["thermal-conductivity", "above", "310 W/m/K", "at", "300K"]);
        assert_eq!(names(&close), [GOLD]);
        assert!(close.text(&request).contains("a part may miss the limit"));
        let (request, clear) = found(&["thermal-conductivity", "above", "250 W/m/K", "at", "300K"]);
        assert_eq!(names(&clear), [GOLD]);
        assert!(!clear.text(&request).contains("may miss"));
        // The spread from part to part counts as well.
        let ratio = asked(&["poisson-ratio", "above", "0.3"]).unwrap();
        let wanted = &ratio.wanted[0];
        let mut part = sample(0.32);
        assert!(!wanted.may_miss(&part));
        part.product_variation.minimum = Some(0.28);
        assert!(wanted.may_miss(&part));
    }

    fn sample(value: f64) -> PropertySample {
        PropertySample {
            value,
            dims: Dims::NONE,
            quantity: fs_qty::QuantitySpec::dimensional(Dims::NONE),
            uncertainty: fs_matdb::UncertaintyModel::Unstated,
            product_variation: ProductVariation::default(),
        }
    }

    #[test]
    fn a_card_that_leaves_a_condition_open_is_named_and_not_guessed() {
        let (request, foam) = found(&["thermal-conductivity", "below", "0.1 W/m/K"]);
        assert!(foam.found.is_empty());
        assert_eq!(foam.open.len(), 1);
        assert_eq!(foam.open[0].0, FOAM);
        let json = crate::json_read::JsonValue::parse(&foam.json(&request)).unwrap();
        let open = json.get("needs_a_condition").unwrap().as_array().unwrap();
        assert_eq!(open[0].get("card").unwrap().as_str(), Some(FOAM));
    }

    #[test]
    fn values_under_conditions_that_contradict_each_other_are_not_put_together() {
        // The wet concrete weighs 2390 kg/m3 and the dry one 2240. The conductivity was measured on the dry one.
        let (_, both) = found(&["density", "above", "2 g/cm^3", "thermal-conductivity"]);
        assert_eq!(names(&both), [SHEET, ALUMINUM, CONCRETE]);
        let concrete = &both.found[2].values;
        assert_eq!(concrete[0].0.sample.value.to_bits(), 2240.0_f64.to_bits());
        assert_eq!(concrete[1].0.sample.value.to_bits(), 1.88_f64.to_bits());
        assert!(both.apart.is_empty());
        let (request, wet) = found(&["density", "above", "2.3 g/cm^3", "thermal-conductivity"]);
        assert_eq!(names(&wet), [SHEET, ALUMINUM]);
        assert_eq!(wet.apart, [CONCRETE]);
        assert!(
            wet.text(&request)
                .contains("only_under_different_conditions=concrete")
        );
    }

    #[test]
    fn a_question_that_cannot_be_answered_says_what_to_write() {
        for (words, said) in [
            (&["above", "3 K"][..], "comes before any property"),
            (&["density", "above"], "needs a value"),
            (&["density", "above", "heavy"], "cannot be read"),
            (
                &["density", "above", "3 g/cm^3", "below", "2 g/cm^3"],
                "nothing can be",
            ),
            (
                &["density", "above", "3 g/cm^3", "below", "2 K"],
                "different units",
            ),
            (&["density", "density"], "named twice"),
            (&["density", "at", "300 W"], "is no temperature"),
            (&["density", "--fast"], "is not known here"),
            (&["at", "300K"], "no property is named"),
        ] {
            let error = asked(words).err().unwrap();
            assert!(error.contains(said), "{words:?}: {error}");
        }
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assemblies/packs");
        let answer = |words: &[&str]| {
            let mut words: Vec<String> = words.iter().map(|&word| word.to_owned()).collect();
            words.extend(["in".to_owned(), folder.to_string_lossy().into_owned()]);
            run(&words, OutputMode::Text)
        };
        let unknown = answer(&["conductivity"]);
        assert_eq!(unknown.exit_code, exit::INPUT);
        assert!(
            unknown.stderr.contains("thermal-conductivity"),
            "{}",
            unknown.stderr
        );
        for words in [&["material", "find", "--help"][..], &["material", "--help"]] {
            let page = crate::run(words.iter().map(|&word| word.to_owned()));
            assert_eq!(page.exit_code, exit::SUCCESS, "{words:?}: {}", page.stderr);
            assert!(page.stdout.contains("material find <property>"));
        }
        let unit = answer(&["density", "above", "3 W/m/K"]);
        assert_eq!(unit.exit_code, exit::INPUT);
        assert!(unit.stderr.contains("kg·m^-3"), "{}", unit.stderr);
    }
}
