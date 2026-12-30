//! Which material names mean one alloy and temper, compound or product. A joint
//! card names the surfaces it was measured between in its source's own words; a
//! body's card has another name for the same metal.

use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The reviewed list: one row per name with the grade its own source states
/// and the words that support it.
const TABLE: &str = include_str!("../../../data/matdb/GRADES.tsv");

/// Every listed name, to the grade it states.
fn grades() -> &'static BTreeMap<&'static str, &'static str> {
    static GRADES: OnceLock<BTreeMap<&'static str, &'static str>> = OnceLock::new();
    GRADES.get_or_init(|| {
        TABLE
            .lines()
            .filter(|line| !line.starts_with('#'))
            .skip(1)
            .filter_map(|line| {
                let mut columns = line.split('\t');
                let (grade, name) = (columns.next()?, columns.next()?);
                Some((name, grade))
            })
            .collect()
    })
}

/// Whether two names state one material: the same text, or one grade in
/// `data/matdb/GRADES.tsv`. A name is the `chemistry` of a
/// [`crate::MaterialStateId`], or `chemistry/phase/process` for a card that
/// keeps its temper there. A name the list does not hold matches only itself,
/// so pure aluminum never answers for 6061-T6.
#[must_use]
pub fn same_material(a: &str, b: &str) -> bool {
    a == b
        || match (grades().get(a), grades().get(b)) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn g0_only_names_whose_sources_state_one_grade_match() {
        let (alloy, card) = ("6061-T6 aluminum alloy", "aluminum-6061-t6-cryogenic");
        assert!(same_material(alloy, card) && same_material(card, alloy));
        assert!(same_material(alloy, "Aluminum 6061/wrought/T6"));
        // Pure aluminum, another temper's name, a name without its temper and an unlisted name are other materials.
        for other in [
            "aluminum-pure-nbs-c447",
            "6061-O aluminum alloy",
            "Aluminum 6061",
            "Aluminum 6061/wrought/O",
            "Aluminum 7075/sheet/T6",
            "stainless-304a-nasa-cr-71699",
        ] {
            assert!(!same_material(alloy, other), "{other}");
            assert!(same_material(other, other));
        }
        // Low-carbon 316L is not 316.
        assert!(!same_material(
            "Type 316L austenitic stainless steel",
            "stainless-316-nist-cryogenic"
        ));
    }

    /// Every row is complete and single, and names a pack or a joint surface that exists.
    #[test]
    fn g0_every_listed_name_is_in_the_catalogue() {
        let catalogue = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/matdb/seed-v1");
        let mut surfaces = Vec::new();
        for pack in std::fs::read_dir(&catalogue).unwrap() {
            let joint = pack.unwrap().path().join("interface.tsv");
            let Ok(text) = std::fs::read_to_string(joint) else {
                continue;
            };
            surfaces.extend(
                text.lines()
                    .filter(|line| line.starts_with("surface_"))
                    .filter_map(|line| line.split('\t').nth(1).map(str::to_owned)),
            );
        }
        // The cards beside the examples, by name, form and temper.
        let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/packs");
        let states: Vec<_> = std::fs::read_dir(&shipped)
            .unwrap()
            .map(|file| file.unwrap().path())
            .filter(|path| path.extension().is_some_and(|end| end == "fsmcdpk"))
            .map(|path| {
                let bytes = std::fs::read(path).unwrap();
                let pack = crate::NormalizedMaterialCardPack::from_bytes(&bytes).unwrap();
                let id = pack.card().id();
                format!("{}/{}/{}", id.chemistry, id.phase, id.process)
            })
            .collect();
        let mut rows = TABLE.lines().filter(|line| !line.starts_with('#'));
        assert_eq!(rows.next(), Some("grade\tname\tbasis"));
        let mut count = 0;
        for row in rows {
            let columns: Vec<_> = row.split('\t').collect();
            assert!(columns.len() == 3 && !columns.contains(&""), "{row}");
            let name = columns[1];
            let known = catalogue.join(name).is_dir()
                || surfaces.iter().chain(&states).any(|known| known == name);
            assert!(known, "`{name}` is neither a pack nor a joint surface");
            count += 1;
        }
        assert_eq!(grades().len(), count, "a name is listed twice");
    }
}
