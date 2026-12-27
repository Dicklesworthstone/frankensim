//! One vocabulary for property names. A card keeps the spelling its source
//! package published; a solver asks for a property and gets every claim on it,
//! whichever accepted spelling the card uses.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The maintained list: one row per property with its unit dimensions, its
/// definition and the other spellings that mean the same quantity.
const TABLE: &str = include_str!("../../../data/matdb/PROPERTY_NAMES.tsv");

/// The columns of every row of the list.
pub(super) fn rows() -> impl Iterator<Item = Vec<&'static str>> {
    TABLE
        .lines()
        .filter(|line| !line.starts_with('#'))
        .skip(1)
        .map(|line| line.split('\t').collect())
}

/// Every listed synonym, to the property it names.
fn synonyms() -> &'static BTreeMap<&'static str, &'static str> {
    static SYNONYMS: OnceLock<BTreeMap<&'static str, &'static str>> = OnceLock::new();
    SYNONYMS.get_or_init(|| {
        rows()
            .filter_map(|columns| Some((*columns.first()?, *columns.get(3)?)))
            .flat_map(|(name, synonyms)| {
                synonyms
                    .split(',')
                    .filter(|synonym| !synonym.is_empty())
                    .map(move |synonym| (synonym, name))
            })
            .collect()
    })
}

/// The one name of the property `spelling` refers to. A hyphen and an
/// underscore are the same letter; any other synonym has to be listed in
/// `data/matdb/PROPERTY_NAMES.tsv`. An unlisted name is its own property, so
/// `apparent-thermal-conductivity` never answers for `thermal-conductivity`.
#[must_use]
pub fn canonical_property_name(spelling: &str) -> Cow<'_, str> {
    let folded = if spelling.contains('-') {
        Cow::Owned(spelling.replace('-', "_"))
    } else {
        Cow::Borrowed(spelling)
    };
    match synonyms().get(folded.as_ref()) {
        Some(name) => Cow::Borrowed(name),
        None => folded,
    }
}
