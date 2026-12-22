//! MP-0 property names list (`data/matdb/PROPERTY_NAMES.tsv`, franken_electrician
//! bead B-W0-MP-00), checked by a unit test rather than a `check-*` gate.
//!
//! Fails on a duplicate spelling, a unit-dimension conflict, a name the seed-v1
//! Cu and Al conductor cards use (or that the MP-1 and MP-2 rows name) that the
//! list lacks, and an alias that `data/matdb` uses more often than its listed
//! name (majority usage wins). One JSONL verdict per case.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

const HEADER: &str = "name\tunit_dimension\tdefinition\taliases";
const CONDUCTOR_CARDS: [&str; 2] = [
    "copper-annealed-iacs-nbs-hb100",
    "aluminum-ec-h19-nbs-hb109",
];
const MP_ROW_NAMES: [&str; 3] = [
    "electrical_resistivity",
    "specific_heat_capacity",
    "density",
];

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"xtask/property_names\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

#[derive(Debug, Clone)]
struct Row {
    name: String,
    dims: [i8; 6],
    aliases: Vec<String>,
}

fn snake(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn parse(text: &str) -> Result<Vec<Row>, String> {
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    if lines.next() != Some(HEADER) {
        return Err("first non-comment line must be the column header".into());
    }
    let mut rows = Vec::new();
    for (i, line) in lines.enumerate() {
        // An empty trailing aliases field is invisible and editors strip it, so a row may
        // omit the aliases column entirely; any other column count is refused.
        let cols: Vec<&str> = line.split('\t').collect();
        if !(3..=4).contains(&cols.len()) {
            return Err(format!(
                "row {i}: expected 3 or 4 columns, got {}",
                cols.len()
            ));
        }
        let name = cols[0].to_string();
        if !snake(&name) {
            return Err(format!(
                "row {i}: name {name:?} is not lowercase snake_case"
            ));
        }
        let inner = cols[1]
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| format!("{name}: unit_dimension must be [m,kg,s,K,A,mol]"))?;
        let parts: Vec<i8> = inner
            .split(',')
            .map(|p| p.trim().parse::<i8>())
            .collect::<Result<_, _>>()
            .map_err(|e| format!("{name}: unit_dimension: {e}"))?;
        let dims: [i8; 6] = parts
            .try_into()
            .map_err(|_| format!("{name}: unit_dimension needs six exponents"))?;
        if cols[2].trim().is_empty() {
            return Err(format!("{name}: empty definition"));
        }
        let aliases: Vec<String> = cols
            .get(3)
            .copied()
            .unwrap_or("")
            .split(',')
            .filter(|a| !a.is_empty())
            .map(str::to_string)
            .collect();
        if let Some(a) = aliases.iter().find(|a| !snake(a)) {
            return Err(format!("{name}: alias {a:?} is not lowercase snake_case"));
        }
        rows.push(Row {
            name,
            dims,
            aliases,
        });
    }
    Ok(rows)
}

/// Property-name usage counts over every card in `data/matdb`.
fn usage() -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let matdb = repo().join("data/matdb");
    for pack in std::fs::read_dir(&matdb).unwrap().flatten() {
        let Ok(cards) = std::fs::read_dir(pack.path()) else {
            continue;
        };
        for card in cards.flatten() {
            let Ok(text) = std::fs::read_to_string(card.path().join("properties.tsv")) else {
                continue;
            };
            for line in text.lines() {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() > 3 && matches!(cols[0], "scalar" | "curve") {
                    *counts.entry(cols[3].to_string()).or_insert(0) += 1;
                }
            }
        }
    }
    counts
}

fn card_names(card: &str) -> BTreeSet<String> {
    let path = repo()
        .join("data/matdb/seed-v1")
        .join(card)
        .join("properties.tsv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .map(|l| l.split('\t').collect::<Vec<_>>())
        .filter(|c| c.len() > 3 && matches!(c[0], "scalar" | "curve"))
        .map(|c| c[3].to_string())
        .collect()
}

/// Every defect in `rows`, given the names that must be present and the
/// corpus usage counts.
fn lint(rows: &[Row], required: &BTreeSet<String>, usage: &BTreeMap<String, usize>) -> Vec<String> {
    let mut defects = Vec::new();
    let mut seen: BTreeMap<&str, (&str, [i8; 6])> = BTreeMap::new();
    for row in rows {
        for spelling in std::iter::once(&row.name).chain(&row.aliases) {
            if let Some((owner, dims)) = seen.insert(spelling, (&row.name, row.dims)) {
                if dims == row.dims {
                    defects.push(format!(
                        "duplicate spelling {spelling:?} ({owner} and {})",
                        row.name
                    ));
                } else {
                    defects.push(format!(
                        "unit-dimension conflict on {spelling:?}: {owner} {dims:?} vs {} {:?}",
                        row.name, row.dims
                    ));
                }
            }
        }
        let used = usage.get(&row.name).copied().unwrap_or(0);
        for alias in &row.aliases {
            let alias_used = usage.get(alias).copied().unwrap_or(0);
            if alias_used > used {
                defects.push(format!(
                    "majority usage: alias {alias:?} ({alias_used}) outnumbers {} ({used})",
                    row.name
                ));
            }
        }
    }
    for name in required {
        if !rows.iter().any(|r| &r.name == name) {
            defects.push(format!("missing required name {name:?}"));
        }
    }
    defects
}

fn required() -> BTreeSet<String> {
    let mut names: BTreeSet<String> = MP_ROW_NAMES.iter().map(|s| (*s).to_string()).collect();
    for card in CONDUCTOR_CARDS {
        names.extend(card_names(card));
    }
    names
}

fn list_text() -> String {
    std::fs::read_to_string(repo().join("data/matdb/PROPERTY_NAMES.tsv")).unwrap()
}

#[test]
fn names_list_is_consistent_and_complete() {
    let rows = parse(&list_text()).unwrap();
    let required = required();
    verdict(
        "required-includes-card-names",
        required.contains("electrical_resistivity"),
        &format!("{required:?}"),
    );
    let defects = lint(&rows, &required, &usage());
    verdict("lint-clean", defects.is_empty(), &format!("{defects:?}"));
}

/// Solvers ask for a property by the name in this list. No source package may
/// publish one property under two spellings, or that question has two answers.
#[test]
fn every_source_package_publishes_a_property_under_one_name() {
    let mut clashes = Vec::new();
    let (mut packages, mut conductors) = (0, 0);
    for set in std::fs::read_dir(repo().join("data/matdb"))
        .unwrap()
        .flatten()
    {
        let Ok(sources) = std::fs::read_dir(set.path()) else {
            continue;
        };
        for source in sources.flatten() {
            let Ok(text) = std::fs::read_to_string(source.path().join("manifest.tsv")) else {
                continue;
            };
            packages += 1;
            let mut published: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
            for name in text
                .lines()
                .filter_map(|line| line.strip_prefix("property\t")?.split('\t').nth(1))
            {
                published
                    .entry(fs_matdb::canonical_property_name(name).into_owned())
                    .or_default()
                    .insert(name);
            }
            conductors += usize::from(
                published.contains_key("thermal_conductivity")
                    && published.contains_key("electrical_resistivity"),
            );
            clashes.extend(
                published
                    .into_values()
                    .filter(|names| names.len() > 1)
                    .map(|names| format!("{}: {names:?}", source.path().display())),
            );
        }
    }
    verdict(
        "one-name-per-property",
        packages > 900 && clashes.is_empty(),
        &format!("{packages} packages; {clashes:?}"),
    );
    // What `frankensim electrothermal` needs from a card.
    verdict(
        "electrothermal-materials",
        conductors >= 38,
        &format!("{conductors} packages state both conductivity and resistivity"),
    );
}

#[test]
fn header_records_acknowledgement_or_dated_fallback() {
    let text = list_text();
    let ack = text
        .lines()
        .find_map(|l| l.strip_prefix("# hvac_acknowledgement: "))
        .unwrap_or("");
    let fallback = text.lines().any(|l| l.starts_with("# fallback: "));
    let dated = ack.contains("deadline 20");
    verdict(
        "header",
        !ack.is_empty() && (!ack.starts_with("pending") || (dated && fallback)),
        ack,
    );
}

#[test]
fn lint_catches_planted_defects() {
    let row = |name: &str, dims: [i8; 6], aliases: &[&str]| Row {
        name: name.into(),
        dims,
        aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
    };
    let rho = [3, 1, -3, 0, -2, 0];
    let none = BTreeMap::new();
    let req: BTreeSet<String> = ["electrical_resistivity".to_string()].into();
    let dup = lint(
        &[
            row("electrical_resistivity", rho, &[]),
            row("electrical_resistivity", rho, &[]),
        ],
        &req,
        &none,
    );
    verdict(
        "planted/duplicate",
        dup.iter().any(|d| d.starts_with("duplicate")),
        &format!("{dup:?}"),
    );
    let conflict = lint(
        &[
            row("electrical_resistivity", rho, &["cp"]),
            row("specific_heat_capacity", [2, 0, -2, -1, 0, 0], &["cp"]),
        ],
        &req,
        &none,
    );
    verdict(
        "planted/unit-dimension-conflict",
        conflict
            .iter()
            .any(|d| d.starts_with("unit-dimension conflict")),
        &format!("{conflict:?}"),
    );
    let missing = lint(&[row("density", [-3, 1, 0, 0, 0, 0], &[])], &req, &none);
    verdict(
        "planted/missing-card-name",
        missing
            .iter()
            .any(|d| d.contains("missing required name \"electrical_resistivity\"")),
        &format!("{missing:?}"),
    );
    let counts: BTreeMap<String, usize> = [
        ("specific_heat".to_string(), 9),
        ("specific_heat_capacity".to_string(), 2),
    ]
    .into();
    let minority = lint(
        &[
            row("electrical_resistivity", rho, &[]),
            row(
                "specific_heat_capacity",
                [2, 0, -2, -1, 0, 0],
                &["specific_heat"],
            ),
        ],
        &req,
        &counts,
    );
    verdict(
        "planted/minority-name",
        minority.iter().any(|d| d.starts_with("majority usage")),
        &format!("{minority:?}"),
    );
    verdict(
        "planted/bad-dims",
        parse(&format!(
            "{HEADER}\ndensity\t[-3,1,0]\tMass per volume.\t\n"
        ))
        .is_err(),
        "five-exponent vector refused",
    );
    // Column count: an omitted aliases column parses as no aliases; 2 or 5 columns refuse.
    let three = parse(&format!(
        "{HEADER}\ndensity\t[-3,1,0,0,0,0]\tMass per volume.\n"
    ));
    verdict(
        "planted/aliases-column-omitted-is-empty",
        three
            .as_ref()
            .is_ok_and(|r| r.len() == 1 && r[0].aliases.is_empty()),
        &format!("{three:?}"),
    );
    for (label, row) in [
        ("planted/two-columns", "density\t[-3,1,0,0,0,0]"),
        (
            "planted/five-columns",
            "density\t[-3,1,0,0,0,0]\tMass per volume.\t\textra",
        ),
    ] {
        verdict(
            label,
            parse(&format!("{HEADER}\n{row}\n")).is_err(),
            "column count outside 3..=4 refused",
        );
    }
}
