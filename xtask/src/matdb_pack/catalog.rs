//! Search the shipped source catalog and inspect the actual compiled claims.
//! Property presence is a discovery aid, not admission of a compatible model.

use fs_matdb::compiler::{CompiledPack, compile_manifest, read_manifest};
use fs_matdb::{
    ClaimSelection, ClaimSet, MaterialAnswer, PropertyValue, QueryPoint, SelectionPolicy,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

const USAGE: &str = "usage: cargo run -p xtask -- matdb-catalog [--search TEXT]... [--property NAME]... [--basis BASIS]... [--pack ID] [--at AXIS=VALUE]... [--range AXIS=LOW:HIGH]...\n\
Search is case-insensitive across source/pack IDs, citations, specimens and properties.\n\
All terms and required properties must match. --pack selects an exact source\n\
directory name (internal pack IDs may repeat across sources) and prints source\n\
conditions, SI values, quantity types and observation caveats for one exact ID.\n\
Species/model inspection is metadata-only. Refused sources remain visible in\n\
unfiltered listings with their error; property filters select compiled claims.\n\
Property presence alone does not establish a common valid state or model.\n\
--basis keeps the sources whose numbers may be published on that basis: licensed,\n\
public-domain, permission, own-work, facts-with-citation or not-established. The\n\
last two are no licence. data/matdb/SOURCES.tsv explains them and is their source.\n\
--at requires --property and evaluates every requested property at one explicit\n\
state, using canonical SI coordinates (temperature in kelvin) and each source's\n\
declared axis quantities. Every supplied axis must be declared by every selected\n\
claim; missing axes, unsupported states, incompatible schemas and ambiguous\n\
claims refuse. No extrapolation or automatic source-condition defaults.\n\
--range requires --property and admits every requested property throughout the\n\
inclusive coordinate box, with --at fixing the remaining source conditions.\n\
One unchanged claim must support each whole range; discrete samples, gaps,\n\
interior ambiguity and source switching refuse. It never stitches sources.\n\
Range output gives lower/upper corner values, not property extrema or error bounds.\n\
State-filtered listings add evaluated-si and query-point columns. Values remain\n\
Estimate-level source evaluations, not a qualified coupled material model.";

/// On what basis each source's numbers may be published, one row per folder.
const SOURCES: &str = "data/matdb/SOURCES.tsv";
const SOURCE_COLUMNS: &str = "source_id\tkind\tbasis\tlicence\tlink\tdecided_by\tdate\tnote";
/// What can stand behind a manifest's `redistribution permitted`.
const BASES: [&str; 6] = [
    "licensed",
    "public-domain",
    "permission",
    "own-work",
    "facts-with-citation",
    "not-established",
];
/// The basis of a source without a row in [`SOURCES`].
const NOT_LISTED: &str = "not-listed";

/// One row of [`SOURCES`].
struct Reuse {
    kind: String,
    basis: String,
    licence: String,
    link: String,
    decided_by: String,
    date: String,
    note: String,
}

/// Every row of [`SOURCES`] by source folder. A tree without the file has none.
///
/// # Errors
/// A row that is repeated, names no known basis, or says `licensed` without
/// naming the licence and where to read it.
fn reuse(root: &Path) -> Result<BTreeMap<String, Reuse>, String> {
    let path = root.join(SOURCES);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    if lines.next() != Some(SOURCE_COLUMNS) {
        return Err(format!("{SOURCES}: the columns must be {SOURCE_COLUMNS:?}"));
    }
    let mut rows = BTreeMap::new();
    for line in lines {
        let cells: Vec<&str> = line.split('\t').collect();
        let [id, kind, basis, licence, link, decided_by, date, note] = cells[..] else {
            return Err(format!("{SOURCES}: {line:?} does not have eight cells"));
        };
        if cells.iter().any(|cell| cell.trim().is_empty()) {
            return Err(format!(
                "{SOURCES}: {id} has an empty cell; write - for none"
            ));
        }
        if !BASES.contains(&basis) {
            return Err(format!("{SOURCES}: {id} names no known basis: {basis:?}"));
        }
        if basis == "licensed" && (licence == "-" || link == "-") {
            return Err(format!(
                "{SOURCES}: {id} says licensed without the licence's name and link"
            ));
        }
        let row = Reuse {
            kind: kind.to_owned(),
            basis: basis.to_owned(),
            licence: licence.to_owned(),
            link: link.to_owned(),
            decided_by: decided_by.to_owned(),
            date: date.to_owned(),
            note: note.to_owned(),
        };
        if rows.insert(id.to_owned(), row).is_some() {
            return Err(format!("{SOURCES}: {id} has two rows"));
        }
    }
    Ok(rows)
}

#[derive(Default)]
struct Options {
    search: Vec<String>,
    properties: BTreeSet<String>,
    bases: BTreeSet<String>,
    pack: Option<String>,
    at: BTreeMap<String, f64>,
    ranges: BTreeMap<String, (f64, f64)>,
}

impl Options {
    fn evaluates_state(&self) -> bool {
        !self.at.is_empty() || !self.ranges.is_empty()
    }
}

fn options(args: &[String]) -> Result<Options, String> {
    let mut result = Options::default();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if !matches!(
            flag.as_str(),
            "--search" | "--property" | "--basis" | "--pack" | "--at" | "--range"
        ) {
            return Err(format!("unknown catalog option {flag:?}\n{USAGE}"));
        }
        let value = args
            .next()
            .filter(|value| !value.trim().is_empty() && !value.starts_with("--"))
            .ok_or_else(|| format!("{flag} requires a nonempty value\n{USAGE}"))?;
        match flag.as_str() {
            "--search" => result.search.push(value.to_lowercase()),
            "--property" => {
                result.properties.insert(value.clone());
            }
            "--basis" => {
                if !BASES.contains(&value.as_str()) {
                    return Err(format!(
                        "unknown basis {value:?}; one of {}",
                        BASES.join(", ")
                    ));
                }
                result.bases.insert(value.clone());
            }
            "--pack" => {
                if result.pack.replace(value.clone()).is_some() {
                    return Err("--pack may be supplied only once".into());
                }
            }
            "--at" => {
                let (axis, coordinate) = value
                    .split_once('=')
                    .filter(|(axis, _)| {
                        !axis.trim().is_empty() && !axis.contains(char::is_whitespace)
                    })
                    .ok_or_else(|| "--at requires AXIS=VALUE in canonical SI".to_owned())?;
                let coordinate = coordinate
                    .parse::<f64>()
                    .ok()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| format!("--at {axis}: coordinate must be a finite SI number"))?;
                if result.at.insert(axis.to_owned(), coordinate).is_some() {
                    return Err(format!("--at axis {axis:?} may be supplied only once"));
                }
            }
            "--range" => {
                let (axis, endpoints) = value
                    .split_once('=')
                    .filter(|(axis, _)| {
                        !axis.trim().is_empty() && !axis.contains(char::is_whitespace)
                    })
                    .ok_or_else(|| "--range requires AXIS=LOW:HIGH in canonical SI".to_owned())?;
                let (low, high) = endpoints
                    .split_once(':')
                    .ok_or_else(|| "--range requires AXIS=LOW:HIGH in canonical SI".to_owned())?;
                let number = |text: &str| {
                    text.parse::<f64>()
                        .ok()
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| {
                            format!("--range {axis}: endpoints must be finite SI numbers")
                        })
                };
                let (low, high) = (number(low)?, number(high)?);
                if low > high {
                    return Err(format!("--range {axis}: LOW must not exceed HIGH"));
                }
                if result.ranges.insert(axis.to_owned(), (low, high)).is_some() {
                    return Err(format!("--range axis {axis:?} may be supplied only once"));
                }
            }
            _ => unreachable!(),
        }
    }
    if result.evaluates_state() && result.properties.is_empty() {
        return Err("--at and --range require at least one --property to evaluate".into());
    }
    if let Some(axis) = result
        .at
        .keys()
        .find(|axis| result.ranges.contains_key(*axis))
    {
        return Err(format!("axis {axis:?} cannot be both --at and --range"));
    }
    Ok(result)
}

#[derive(Debug)]
struct StateEvaluation {
    lower: QueryPoint,
    upper: QueryPoint,
    lower_answers: Vec<MaterialAnswer>,
    upper_answers: Vec<MaterialAnswer>,
}

/// Evaluate complete property keys without inventing coordinates or choosing
/// among conflicting observations. The extra-axis check is intentionally
/// stricter than the generic evaluator, which permits irrelevant coordinates.
fn evaluate_state(set: &ClaimSet, options: &Options) -> Result<StateEvaluation, String> {
    let mut keys = Vec::new();
    let mut axes = BTreeMap::new();
    for name in &options.properties {
        let candidates = set.claims_for(name);
        let (_, first) = candidates
            .first()
            .ok_or_else(|| format!("unknown property {name:?}"))?;
        if candidates.iter().any(|(_, claim)| claim.key != first.key) {
            return Err(format!(
                "{name}: incompatible property contexts; inspect exact claim keys"
            ));
        }
        keys.push(first.key.clone());
        for (_, claim) in candidates {
            for axis in claim.validity.bounds().keys() {
                let quantity = claim.validity.axis_quantities().get(axis).copied();
                if let Some(previous) = axes.insert(axis.clone(), quantity)
                    && previous != quantity
                {
                    return Err(format!(
                        "axis {axis:?} has incompatible quantity declarations"
                    ));
                }
            }
        }
    }
    let mut lower = QueryPoint::new();
    let mut upper = QueryPoint::new();
    let coordinates = options
        .at
        .iter()
        .map(|(axis, value)| (axis, (*value, *value)))
        .chain(options.ranges.iter().map(|(axis, range)| (axis, *range)));
    for (axis, (lo, hi)) in coordinates {
        let insert = |point: QueryPoint, coordinate| match axes.get(axis) {
            Some(Some(quantity)) => point
                .with_quantity(axis, *quantity, coordinate)
                .map_err(|error| format!("axis {axis:?}: {error}")),
            Some(None) => point
                .with(axis, coordinate)
                .map_err(|error| format!("axis {axis:?}: {error}")),
            None => {
                return Err(format!(
                    "requested properties do not declare state axis {axis:?}"
                ));
            }
        };
        lower = insert(lower, lo)?;
        upper = insert(upper, hi)?;
    }
    let mut lower_answers = Vec::new();
    let mut upper_answers = Vec::new();
    for key in keys {
        let answer = if options.ranges.is_empty() {
            set.query_typed(&key, &lower, SelectionPolicy::SingleClaimOnly)
                .map_err(|error| format!("{}: {error}", key.name()))?
        } else {
            let envelope = set
                .query_envelope_typed(
                    &key,
                    &lower,
                    &upper,
                    ClaimSelection::Policy(SelectionPolicy::SingleClaimOnly),
                )
                .map_err(|error| format!("{}: {error}", key.name()))?;
            upper_answers.push(envelope.upper);
            envelope.lower
        };
        let selected = set
            .claim(answer.receipt.selected)
            .expect("selected admitted claim");
        for axis in options.at.keys().chain(options.ranges.keys()) {
            if !selected.validity.bounds().contains_key(axis) {
                return Err(format!(
                    "{}: selected claim does not declare state axis {axis:?}",
                    key.name()
                ));
            }
        }
        lower_answers.push(answer);
    }
    Ok(StateEvaluation {
        lower,
        upper,
        lower_answers,
        upper_answers,
    })
}

fn evaluated_cell(answers: &[MaterialAnswer]) -> String {
    answers
        .iter()
        .map(|answer| {
            let sample = &answer.evidence.value;
            format!(
                "{}={} [{:?}; Estimate; claim={}; {:?}; uncertainty={:?}]",
                answer.receipt.property,
                sample.value,
                sample.quantity,
                answer.receipt.selected.0,
                answer.receipt.decision,
                sample.uncertainty
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn claims(pack: &CompiledPack) -> Option<&ClaimSet> {
    match pack {
        CompiledPack::Material(pack) => Some(pack.claims()),
        CompiledPack::MaterialCard(pack) => Some(pack.claims_pack().claims()),
        CompiledPack::Interface(pack) => Some(pack.claims_pack().claims()),
        CompiledPack::Model(_) | CompiledPack::Species(_) => None,
    }
}

fn family(pack: &CompiledPack) -> &'static str {
    match pack {
        CompiledPack::Material(_) => "material",
        CompiledPack::MaterialCard(_) => "material-card",
        CompiledPack::Interface(_) => "interface",
        CompiledPack::Model(_) => "model",
        CompiledPack::Species(_) => "species",
    }
}

/// Escape text without allowing source annotations to create extra TSV records.
fn cell(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn detail(output: &mut String, pack: &CompiledPack) {
    let Some(claims) = claims(pack) else {
        return;
    };
    for (id, claim) in claims.claims_ordered() {
        writeln!(
            output,
            "claim\t{}\t{}\t{:?}\t{:?}\t{:?}",
            id.0,
            cell(claim.key.name()),
            claim.key.quantity(),
            claim.interpolation,
            claim.uncertainty
        )
        .unwrap();
        match &claim.value {
            PropertyValue::Scalar { value, .. } => {
                writeln!(output, "value\t{}\t{value}", id.0).unwrap();
            }
            PropertyValue::Curve {
                abscissa, knots, ..
            } => {
                for (x, y) in knots {
                    writeln!(output, "knot\t{}\t{}\t{x}\t{y}", id.0, cell(abscissa)).unwrap();
                }
            }
            PropertyValue::Surface2D {
                axes,
                samples,
                triangles,
                ..
            } => {
                for (index, sample) in samples.iter().enumerate() {
                    writeln!(
                        output,
                        "sample\t{}\t{index}\t{}\t{}\t{}\t{}\t{}",
                        id.0,
                        cell(&axes[0]),
                        sample.0[0],
                        cell(&axes[1]),
                        sample.0[1],
                        sample.1
                    )
                    .unwrap();
                }
                for triangle in triangles {
                    writeln!(
                        output,
                        "triangle\t{}\t{}\t{}\t{}",
                        id.0, triangle[0], triangle[1], triangle[2]
                    )
                    .unwrap();
                }
            }
        }
        for (axis, (lo, hi)) in claim.validity.bounds() {
            writeln!(
                output,
                "axis\t{}\t{}\t{lo}\t{hi}\t{:?}",
                id.0,
                cell(axis),
                claim.validity.axis_quantities().get(axis)
            )
            .unwrap();
        }
        for observation in &claim.observations {
            writeln!(output, "claim-observation\t{}\t{}", id.0, observation.0).unwrap();
        }
    }
    for id in claims.observation_ids() {
        if let Some(observation) = claims.observation(id) {
            writeln!(
                output,
                "observation\t{}\t{}\t{}\t{}",
                id.0,
                cell(&observation.specimen),
                cell(&observation.method),
                cell(&observation.caveats)
            )
            .unwrap();
        }
    }
}

fn catalog(root: &Path, options: &Options) -> Result<(String, Vec<String>), String> {
    let directory = root.join("data/matdb/seed-v1");
    let mut paths = Vec::new();
    for entry in
        std::fs::read_dir(&directory).map_err(|e| format!("{}: {e}", directory.display()))?
    {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            let path = entry.path().join("manifest.tsv");
            if path.is_file() {
                paths.push(path);
            }
        }
    }
    paths.sort();
    let reuse = reuse(root)?;
    let mut output = String::new();
    let mut warnings = Vec::new();
    let mut found = false;
    if options.pack.is_none() {
        output.push_str(
            "source-id\tpack-id\tfamily\tclaims\tproperties\tmanifest\tstatus\tdiagnostic",
        );
        if !options.ranges.is_empty() {
            output.push_str("\tlower-corner-si\tupper-corner-si\tquery-lower\tquery-upper");
        } else if options.evaluates_state() {
            output.push_str("\tevaluated-si\tquery-point");
        }
        output.push_str("\treuse-basis\n");
    }
    for path in paths {
        let source_id = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("non-UTF-8 source directory: {}", path.display()))?;
        if options.pack.as_ref().is_some_and(|id| id != source_id) {
            continue;
        }
        let rights = reuse.get(source_id);
        let basis = rights.map_or(NOT_LISTED, |row| row.basis.as_str());
        if !options.bases.is_empty() && !options.bases.contains(basis) {
            continue;
        }
        let (manifest, text) =
            read_manifest(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let relative = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
        let compiled = match compile_manifest(&path) {
            Ok(compiled) => compiled,
            Err(error) => {
                let diagnostic = format!("{}: {error}", relative);
                if options.pack.is_some() {
                    return Err(diagnostic);
                }
                // One existing unsupported source must not hide unrelated usable materials.
                // Metadata can identify a refused source, but cannot satisfy a property filter.
                let metadata = format!("{source_id} {text}").to_lowercase();
                if options.properties.is_empty()
                    && options.search.iter().all(|term| metadata.contains(term))
                {
                    writeln!(
                        output,
                        "{}\t{}\tunavailable\t-\t\t{}\trefused\t{}\t{basis}",
                        cell(source_id),
                        cell(&manifest.pack_id),
                        cell(&relative),
                        cell(&diagnostic)
                    )
                    .unwrap();
                }
                warnings.push(diagnostic);
                continue;
            }
        };
        let claim_set = claims(&compiled.pack);
        let properties: BTreeSet<&str> = claim_set
            .into_iter()
            .flat_map(|set| set.claims_ordered().map(|(_, claim)| claim.key.name()))
            .collect();
        if !options
            .properties
            .iter()
            .all(|name| properties.contains(name.as_str()))
        {
            continue;
        }
        let property_text = properties.into_iter().collect::<Vec<_>>().join(",");
        let mut searchable = format!(
            "{} {} {} {}",
            source_id, manifest.pack_id, manifest.citation, property_text
        );
        if let Some(set) = claim_set {
            for id in set.observation_ids() {
                if let Some(observation) = set.observation(id) {
                    write!(
                        searchable,
                        " {} {}",
                        observation.specimen, observation.caveats
                    )
                    .unwrap();
                }
            }
        }
        let searchable = searchable.to_lowercase();
        if !options.search.iter().all(|term| searchable.contains(term)) {
            continue;
        }
        let evaluation = if !options.evaluates_state() {
            None
        } else {
            match claim_set
                .ok_or_else(|| "source has no evaluable material claims".to_owned())
                .and_then(|set| evaluate_state(set, options))
            {
                Ok(evaluation) => Some(evaluation),
                Err(error) if options.pack.is_some() => {
                    return Err(format!(
                        "{source_id}: {error}; inspect --pack without --at or --range for source conditions"
                    ));
                }
                Err(_) => continue,
            }
        };
        found = true;
        if options.pack.is_some() {
            writeln!(
                output,
                "source\t{}\npack\t{}\nfamily\t{}\nmanifest\t{}\ncontent-hash\t{}\ncitation\t{}\nlicense\t{}",
                cell(source_id),
                cell(&manifest.pack_id),
                family(&compiled.pack),
                cell(&relative),
                compiled.pack.content_hash(),
                cell(&manifest.citation),
                cell(&manifest.license)
            )
            .unwrap();
            writeln!(output, "reuse-basis\t{basis}").unwrap();
            if let Some(row) = rights {
                writeln!(
                    output,
                    "reuse-licence\t{}\t{}\nreuse-source-kind\t{}\nreuse-decided-by\t{}\t{}\nreuse-note\t{}",
                    cell(&row.licence),
                    cell(&row.link),
                    cell(&row.kind),
                    cell(&row.decided_by),
                    cell(&row.date),
                    cell(&row.note)
                )
                .unwrap();
            }
            if claim_set.is_some() {
                output.push_str("inspection-scope\tcompiled material claims and observations\n");
                output.push_str(
                    "value-basis\tcoherent SI; quantity descriptors retain semantic kinds\n",
                );
            } else {
                output.push_str("inspection-scope\tmetadata-only; species/model parameters require their dedicated pack reader\n");
            }
            detail(&mut output, &compiled.pack);
            if let Some(evaluated) = &evaluation {
                if options.ranges.is_empty() {
                    writeln!(
                        output,
                        "query-point\t{}",
                        cell(&format!("{:?}", evaluated.lower))
                    )
                    .unwrap();
                    writeln!(
                        output,
                        "evaluated-si\t{}",
                        cell(&evaluated_cell(&evaluated.lower_answers))
                    )
                    .unwrap();
                } else {
                    output.push_str("range-support\tone unchanged source claim per property throughout the requested box; corner values are not extrema or uncertainty bounds\n");
                    writeln!(
                        output,
                        "query-lower\t{}",
                        cell(&format!("{:?}", evaluated.lower))
                    )
                    .unwrap();
                    writeln!(
                        output,
                        "query-upper\t{}",
                        cell(&format!("{:?}", evaluated.upper))
                    )
                    .unwrap();
                    writeln!(
                        output,
                        "lower-corner-si\t{}",
                        cell(&evaluated_cell(&evaluated.lower_answers))
                    )
                    .unwrap();
                    writeln!(
                        output,
                        "upper-corner-si\t{}",
                        cell(&evaluated_cell(&evaluated.upper_answers))
                    )
                    .unwrap();
                }
            }
        } else {
            write!(
                output,
                "{}\t{}\t{}\t{}\t{}\t{}\tcompiled\t",
                cell(source_id),
                cell(&manifest.pack_id),
                family(&compiled.pack),
                claim_set.map_or(0, ClaimSet::claim_count),
                cell(&property_text),
                cell(&relative)
            )
            .unwrap();
            if let Some(evaluated) = &evaluation {
                if options.ranges.is_empty() {
                    write!(
                        output,
                        "\t{}\t{}",
                        cell(&evaluated_cell(&evaluated.lower_answers)),
                        cell(&format!("{:?}", evaluated.lower))
                    )
                    .unwrap();
                } else {
                    write!(
                        output,
                        "\t{}\t{}\t{}\t{}",
                        cell(&evaluated_cell(&evaluated.lower_answers)),
                        cell(&evaluated_cell(&evaluated.upper_answers)),
                        cell(&format!("{:?}", evaluated.lower)),
                        cell(&format!("{:?}", evaluated.upper))
                    )
                    .unwrap();
                }
            }
            writeln!(output, "\t{basis}").unwrap();
        }
    }
    if !found && options.pack.is_some() {
        return Err("no source pack matches the exact ID and supplied filters".into());
    }
    Ok((output, warnings))
}

pub(crate) fn cmd_matdb_catalog(root: &Path, args: &[String]) -> Result<(), String> {
    if args == ["--help"] {
        println!("{USAGE}");
        return Ok(());
    }
    // Buffer results; an exact-pack refusal cannot leave a successful-looking prefix.
    let (output, warnings) = catalog(root, &options(args)?)?;
    for warning in warnings {
        eprintln!("catalog source refused: {warning}");
    }
    print!("{output}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_source_is_visible_without_hiding_usable_materials() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let source = root.join("data/matdb/seed-v1/ensinger-tecamid-66-natural");
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let scratch =
            std::env::temp_dir().join(format!("matdb-catalog-{}-{nonce}", std::process::id()));
        for directory in ["usable", "refused"] {
            let target = scratch.join("data/matdb/seed-v1").join(directory);
            std::fs::create_dir_all(&target).unwrap();
            std::fs::copy(source.join("manifest.tsv"), target.join("manifest.tsv")).unwrap();
            if directory == "usable" {
                std::fs::copy(source.join("properties.tsv"), target.join("properties.tsv"))
                    .unwrap();
            } else {
                std::fs::write(target.join("properties.tsv"), "unsupported source schema\n")
                    .unwrap();
            }
        }
        let (listing, warnings) = catalog(&scratch, &Options::default()).unwrap();
        assert_eq!(listing.lines().count(), 3);
        assert!(
            listing
                .lines()
                .any(|row| row.starts_with("refused\t") && row.contains("\trefused\t"))
        );
        assert!(
            listing
                .lines()
                .any(|row| row.starts_with("usable\t") && row.ends_with("\tcompiled\t\tnot-listed"))
        );
        assert_eq!(warnings.len(), 1);
        let filtered = Options {
            properties: BTreeSet::from(["thermal-conductivity".into()]),
            ..Options::default()
        };
        let (listing, warnings) = catalog(&scratch, &filtered).unwrap();
        assert_eq!(listing.lines().count(), 2);
        assert_eq!(warnings.len(), 1);
        let exact = Options {
            pack: Some("refused".into()),
            ..Options::default()
        };
        assert!(catalog(&scratch, &exact).is_err());
    }

    #[test]
    fn a_source_table_that_overstates_a_right_is_refused() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let scratch =
            std::env::temp_dir().join(format!("matdb-sources-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(scratch.join("data/matdb")).unwrap();
        let read = |rows: &str| {
            let table = format!("# a note\n{SOURCE_COLUMNS}\n{rows}");
            std::fs::write(scratch.join(SOURCES), table).unwrap();
            reuse(&scratch)
        };
        let good = "a\tjournal\tlicensed\tCC BY 4.0\thttps://x\tthe publisher\t2026-12-22\tok\n";
        assert_eq!(read(good).unwrap()["a"].licence, "CC BY 4.0");
        let unnamed = "without the licence's name and link";
        for (rows, why) in [
            (good.replace("https://x", "-"), unnamed),
            (good.replace("CC BY 4.0", "-"), unnamed),
            (good.replace("licensed", "permitted"), "no known basis"),
            (good.replace("\tok", ""), "eight cells"),
            (good.replace("ok", " "), "empty cell"),
            (format!("{good}{good}"), "two rows"),
        ] {
            let refusal = read(&rows).map(|_| ()).unwrap_err();
            assert!(refusal.contains(why), "{refusal}");
        }
    }

    #[test]
    fn filters_are_explicit_and_tsv_cannot_inject_rows() {
        let parsed = options(&[
            "--search".into(),
            "MDF".into(),
            "--property".into(),
            "density".into(),
        ])
        .unwrap();
        assert_eq!(parsed.search, ["mdf"]);
        assert!(parsed.properties.contains("density"));
        for args in [
            vec!["--search"],
            vec!["--search", "--pack"],
            vec!["--pack", "a", "--pack", "b"],
            vec!["--unknown", "x"],
            vec!["--basis", "permitted"],
            vec!["--at", "temperature=293.15"],
            vec!["--property", "density", "--at", "=1"],
            vec!["--property", "density", "--at", "temperature=NaN"],
            vec!["--property", "density", "--at", "temperature=inf"],
            vec!["--property", "density", "--at", "temperature=20C"],
            vec!["--property", "density", "--at", "x=1", "--at", "x=2"],
        ] {
            assert!(options(&args.into_iter().map(str::to_owned).collect::<Vec<_>>()).is_err());
        }
        assert_eq!(cell("a\tb\nc\\d\r"), "a\\tb\\nc\\\\d\\r");
    }

    #[test]
    fn state_queries_refuse_ambiguity_disjoint_support_and_axis_kind_conflicts() {
        use fs_evidence::ValidityDomain;
        use fs_matdb::{
            InterpolationPolicy, PropertyClaim, PropertyKey, Provenance, UncertaintyModel,
        };
        use fs_qty::{Dims, QuantitySpec};

        let scalar = |name: &str, value, lo, hi| PropertyClaim {
            key: PropertyKey::new(name, Dims::NONE),
            value: PropertyValue::Scalar {
                value,
                dims: Dims::NONE,
            },
            validity: ValidityDomain::unconstrained().with_quantity(
                "state",
                QuantitySpec::dimensional(Dims::NONE),
                lo,
                hi,
            ),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: Provenance {
                source: "synthetic catalog regression".into(),
                license: "internal-use".into(),
                artifact: None,
            },
        };
        let mut options = Options {
            properties: BTreeSet::from(["a".into()]),
            at: BTreeMap::from([("state".into(), 1.0)]),
            ..Options::default()
        };
        let mut ambiguous = ClaimSet::new();
        ambiguous.insert_claim(scalar("a", 10.0, 0.0, 1.0)).unwrap();
        ambiguous.insert_claim(scalar("a", 20.0, 0.0, 1.0)).unwrap();
        assert!(
            evaluate_state(&ambiguous, &options)
                .unwrap_err()
                .contains("2 in-domain claims")
        );

        options.properties.insert("b".into());
        let mut disjoint = ClaimSet::new();
        disjoint.insert_claim(scalar("a", 10.0, 0.0, 1.0)).unwrap();
        disjoint.insert_claim(scalar("b", 20.0, 2.0, 3.0)).unwrap();
        assert!(evaluate_state(&disjoint, &options).is_err());
        options.at.insert("state".into(), 2.0);
        assert!(evaluate_state(&disjoint, &options).is_err());

        let mut conflict = ClaimSet::new();
        conflict.insert_claim(scalar("a", 10.0, 0.0, 3.0)).unwrap();
        let mut other = scalar("b", 20.0, 0.0, 3.0);
        other.validity = ValidityDomain::unconstrained().with_quantity(
            "state",
            QuantitySpec::dimensional(Dims([1, 0, 0, 0, 0, 0])),
            0.0,
            3.0,
        );
        conflict.insert_claim(other).unwrap();
        assert!(
            evaluate_state(&conflict, &options)
                .unwrap_err()
                .contains("incompatible quantity")
        );
    }
}
