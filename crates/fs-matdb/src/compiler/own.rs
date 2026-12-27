//! Compile a named card from a supplier's sheet or a personal measurement.
//! Personal data can stay private. Use the catalog compiler for public sources.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use fs_qty::Dims;

use super::{
    CompileError, CompiledPack, MAX_MANIFEST_BYTES, compile_manifest_for, load_sources,
    parse_manifest, read_bounded_regular, verify_passes,
};
use crate::canonical_property_name;

/// The file that says what a source folder holds.
pub const MANIFEST_FILE: &str = "manifest.tsv";

/// A mistake in a source folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mistake {
    /// The stable name of this kind of mistake.
    pub code: &'static str,
    /// The file it is in.
    pub file: PathBuf,
    /// Its line, counted from 1, when one line is to blame.
    pub line: Option<usize>,
    /// What is wrong.
    pub what: String,
    /// What to do about it.
    pub fix: &'static str,
}

impl std::fmt::Display for Mistake {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "{}", self.file.display())?;
        if let Some(line) = self.line {
            write!(out, ":{line}")?;
        }
        write!(out, ": {}. To fix it: {}", self.what, self.fix)
    }
}

impl std::error::Error for Mistake {}

/// Compile a source folder and optionally publish the pack to a new file.
/// A personal folder names its material. Existing catalog folders keep their
/// original family, encoding and content address.
///
/// # Errors
/// The first [`Mistake`] in the folder, or why `output` cannot be written.
pub fn compile_folder(folder: &Path, output: Option<&Path>) -> Result<CompiledPack, Mistake> {
    let manifest = folder.join(MANIFEST_FILE);
    let mut compiled = verify_passes(|| compile_manifest_for(&manifest, true))
        .map_err(|error| locate(folder, &error))?;
    if let Some(output) = output {
        compiled.publish(output).map_err(|error| Mistake {
            code: error.code,
            file: output.to_owned(),
            line: None,
            what: error.detail,
            fix: "name a new file in a folder that exists",
        })?;
    }
    Ok(compiled.pack)
}

/// Look up dimensions from the same vocabulary the solver uses. A new name
/// is allowed. A near miss on a known property deserves a spelling hint.
pub(super) fn check_listed_property(
    claim: &str,
    spelling: &str,
    dims: Dims,
) -> Result<(), CompileError> {
    static LISTED: OnceLock<BTreeMap<&str, (Dims, &str)>> = OnceLock::new();
    let listed = LISTED.get_or_init(|| {
        crate::names::rows()
            .filter_map(|columns| {
                let unit = columns.get(1)?.trim_matches(['[', ']']);
                let exponents = unit
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<_>, _>>()
                    .ok()?;
                Some((
                    *columns.first()?,
                    (Dims(exponents.try_into().ok()?), *columns.get(2)?),
                ))
            })
            .collect()
    });
    let name = canonical_property_name(spelling);
    if let Some((expected, definition)) = listed.get(name.as_ref()) {
        if *expected != dims {
            return Err(CompileError::new(
                "wrong_unit",
                format!("claim:{claim}"),
                format!("the unit does not fit {name} ({definition})"),
            ));
        }
    } else if name.len() >= 8 {
        let nearest = listed
            .keys()
            .copied()
            .filter(|known| known.len().abs_diff(name.len()) <= 2)
            .filter(|known| {
                !name
                    .strip_prefix(*known)
                    .is_some_and(|tail| tail.starts_with('_'))
            })
            .map(|known| (edits(&name, known), known))
            .min();
        if let Some((0..=2, known)) = nearest {
            return Err(CompileError::new(
                "misspelt_property",
                format!("claim:{claim}"),
                format!("unknown property {spelling}. Did you mean {known}?"),
            ));
        }
    }
    Ok(())
}

/// Letters to insert, remove or replace to turn `from` into `to`.
fn edits(from: &str, to: &str) -> usize {
    let mut row: Vec<usize> = (0..=to.len()).collect();
    for (i, a) in from.bytes().enumerate() {
        let mut diagonal = i;
        row[0] = i + 1;
        for (j, b) in to.bytes().enumerate() {
            let replaced = diagonal + usize::from(a != b);
            diagonal = row[j + 1];
            row[j + 1] = replaced.min(diagonal + 1).min(row[j] + 1);
        }
    }
    row[to.len()]
}

/// Preserve the original refusal even when an input changes while locating
/// it. Follow only sources admitted by the compiler's confined file reader.
fn locate(folder: &Path, error: &CompileError) -> Mistake {
    let manifest = folder.join(MANIFEST_FILE);
    let text = read_bounded_regular(&manifest, MAX_MANIFEST_BYTES, "manifest")
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_default();
    let parts: Vec<_> = error.subject.split(':').collect();
    let parsed = parse_manifest(&text).ok();
    let location = match parts.as_slice() {
        ["manifest", "line", line, ..] => Some((manifest.clone(), line.parse().ok())),
        ["source", id, rest @ ..] => parsed.as_ref().and_then(|input| {
            let spec = input.sources.iter().find(|spec| spec.id == *id)?;
            let line = match rest {
                ["line", n, ..] => n.parse().ok(),
                _ => None,
            };
            Some((folder.join(&spec.relative_path), line))
        }),
        [kind, id, rest @ ..] => parsed.as_ref().and_then(|input| {
            load_sources(&manifest, input)
                .ok()?
                .into_iter()
                .find_map(|source| {
                    let line = source_line(&source.text, kind, id, rest)?;
                    Some((folder.join(source.spec.relative_path), Some(line)))
                })
        }),
        _ => None,
    };
    let (file, line) = location.unwrap_or_else(|| (manifest, manifest_line(&text, error.code)));
    Mistake {
        code: error.code,
        file,
        line,
        what: error.detail.clone(),
        fix: remedy(error.code),
    }
}

/// The manifest row that first makes parsing stop for this reason. Parsing stops
/// at its first bad row, so every longer beginning stops there too.
fn manifest_line(text: &str, code: &str) -> Option<usize> {
    if code == "material_not_named" {
        return Some(3);
    }
    if code.starts_with("missing_") {
        // Point to the insertion line, before the sources or at end of file.
        return Some(
            text.lines()
                .position(|s| s.starts_with("source\t"))
                .unwrap_or_else(|| text.lines().count())
                + 1,
        );
    }
    let ends: Vec<usize> = text
        .match_indices('\n')
        .map(|(at, _)| at + 1)
        .chain([text.len()])
        .collect();
    let bad = |end: &usize| {
        let refused = parse_manifest(&text[..*end]).err();
        refused.is_some_and(|error| error.code == code)
    };
    let line = ends.partition_point(|end| !bad(end));
    (line < ends.len()).then_some(line + 1)
}

/// The row of `text` that `kind:id:rest` names, such as `claim:k:uncertainty`.
fn source_line(text: &str, kind: &str, id: &str, rest: &[&str]) -> Option<usize> {
    let find = |matches: &dyn Fn(&[&str]) -> bool| {
        text.lines()
            .position(|row| matches(&row.split('\t').collect::<Vec<_>>()))
            .map(|index| index + 1)
    };
    if kind != "claim" {
        return find(&|row| row.starts_with(&[kind, id]));
    }
    let detail = match rest {
        ["validity", axis, ..] => find(&|row| row.starts_with(&["validity", id, axis])),
        [record @ ("uncertainty" | "variation" | "frame"), ..] => {
            find(&|row| row.starts_with(&[record, id]))
        }
        _ => None,
    };
    let property = |row: &[&str]| {
        !matches!(
            row[0],
            "observation" | "uncertainty" | "variation" | "validity" | "frame"
        ) && row.get(1) == Some(&id)
    };
    detail.or_else(|| find(&property))
}

fn remedy(code: &str) -> &'static str {
    match code {
        "material_not_named" => {
            "insert a row with material, name, phase and condition separated by tabs"
        }
        "wrong_unit" => "give the value in the unit named here, or in one that converts to it",
        "misspelt_property" => "use the listed property name",
        "two_values" => "keep one value or state the distinct conditions for each",
        "unknown_observation" => "add the missing observation row or correct the observation name",
        "missing_citation" => {
            "insert the citation row before the sources and name the supplier sheet or your own measurement"
        }
        "missing_license" => "add the license row and the applicable terms",
        "missing_redistribution_terms" | "redistribution_refused" => {
            "state permitted or private and describe the terms in the redistribution row"
        }
        "missing_sources" => {
            "add a source row with an ID, a relative file name and the material-tsv-v1 profile"
        }
        "uncertainty_dims_mismatch" => "give the uncertainty in the unit of the value",
        "input_unavailable" | "source_unavailable" => {
            "check that the named file is present and readable"
        }
        _ => "compare this row with the supplier example in examples/material-discovery",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    const MANIFEST: &str = "frankensim.matdb-manifest.v1\n\
        pack_id\tacme-alloy-7\n\
        material\tacme-alloy-7\tsolid\tas supplied\n\
        redistribution\tprivate\town use\n\
        citation\tSupplier sheet, ACME alloy 7, revision C\n\
        license\tprivate\n\
        source\tprimary\tproperties.tsv\tmaterial-tsv-v1\n";
    const PROPERTIES: &str = "frankensim.matdb-source.v1\n\
        observation\tsheet\tACME alloy 7 plate\tsupplier sheet\troom temperature\n\
        scalar\tk\tsheet\tthermal_conductivity\t167\tW/m/K\tconstant\n\
        uncertainty\tk\tabsolute\t5\tW/m/K\tnot-given\t-\n\
        validity\tk\tT\t290\t310\tK\n";

    fn folder(manifest: &str, properties: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let folder = std::env::temp_dir().join(format!(
            "frankensim-own-card-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(folder.join(MANIFEST_FILE), manifest).unwrap();
        std::fs::write(folder.join("properties.tsv"), properties).unwrap();
        folder
    }

    #[test]
    fn a_private_folder_becomes_a_card_that_reads_back() {
        let folder = folder(MANIFEST, PROPERTIES);
        let output = folder.join("acme.fsmcdpk");
        let CompiledPack::MaterialCard(card) = compile_folder(&folder, Some(&output)).unwrap()
        else {
            panic!("expected a named material card")
        };
        assert_eq!(card.card().id().chemistry, "acme-alloy-7");
        assert_eq!(card.card().claims_for("thermal_conductivity").len(), 1);
        assert_eq!(card.redistribution_terms(), "private: own use");
        let read = crate::NormalizedMaterialCardPack::from_bytes(&std::fs::read(&output).unwrap());
        assert_eq!(read.unwrap().content_hash(), card.content_hash());
        // The catalog's own build still refuses data nobody may pass on.
        let refused = super::super::compile_manifest(&folder.join(MANIFEST_FILE));
        assert_eq!(refused.err().unwrap().code, "redistribution_refused");
        // An existing card is never overwritten.
        assert_eq!(
            compile_folder(&folder, Some(&output)).unwrap_err().file,
            output
        );
    }

    #[test]
    fn product_variation_survives_a_named_private_card() {
        let manifest = MANIFEST.replacen("manifest.v1", "manifest.v10", 1);
        let folder = folder(
            &manifest,
            &format!("{PROPERTIES}variation\tk\ttolerance\t7\tW/m/K\t-\t-\n"),
        );
        let output = folder.join("alloy.fsmcdpk");
        let card = compile_folder(&folder, Some(&output)).unwrap();
        let bytes = std::fs::read(&output).unwrap();
        let read = crate::NormalizedMaterialCardPack::from_bytes(&bytes).unwrap();
        assert_eq!(card.content_hash(), read.content_hash());
        let point = crate::QueryPoint::new().with("T", 300.0).unwrap();
        let answer = read
            .card()
            .claims()
            .query(
                "thermal_conductivity",
                &point,
                crate::SelectionPolicy::SingleClaimOnly,
            )
            .unwrap();
        let sample = answer.evidence.value;
        assert_eq!(sample.uncertainty.half_width_at(sample.value), Some(5.0));
        assert_eq!(sample.product_variation.tolerance, Some(7.0));
        read.card()
            .claims()
            .verify_receipt(&answer.receipt)
            .unwrap();
    }

    #[test]
    fn the_cast_alloy_retains_the_card_used_for_the_blind_prediction() {
        // examples/blind-heatsink-prediction/results/predictions.json records the
        // independently compiled card used by the original solver run.
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/blind-heatsink-prediction/alsi12-cast");
        let CompiledPack::MaterialCard(pack) = compile_folder(&source, None).unwrap() else {
            panic!("expected the cast alloy card")
        };
        assert_eq!(
            pack.card().content_hash().to_hex(),
            "0de61c4ab80df751b821ff8a97302992d3a94db3cc58f61801f8941e48736f0e"
        );
    }

    #[test]
    fn each_mistake_names_its_file_line_and_remedy() {
        let second = "scalar\tk2\tsheet\tthermal_conductivity\t150\tW/m/K\tconstant\n\
                      uncertainty\tk2\tabsolute\t5\tW/m/K\tnot-given\t-\n\
                      validity\tk2\tT\t290\t310\tK\n";
        let edited = |from: &str, to: &str| PROPERTIES.replace(from, to);
        let in_properties = [
            (edited("167\tW/m/K", "167\tW/m"), "wrong_unit", 3),
            (
                edited("conductivity", "conductvity"),
                "misspelt_property",
                3,
            ),
            (format!("{PROPERTIES}{second}"), "two_values", 6),
            (
                format!(
                    "{PROPERTIES}{}",
                    second.replace("290\t310\tK", "16.85\t36.85\tdegC")
                ),
                "two_values",
                6,
            ),
            (edited("k\tsheet", "k\tshet"), "unknown_observation", 3),
            (edited("5\tW/m/K", "5\tK"), "uncertainty_dims_mismatch", 4),
        ];
        for (properties, code, line) in in_properties {
            let folder = folder(MANIFEST, &properties);
            let mistake = compile_folder(&folder, None).unwrap_err();
            let at = (mistake.code, mistake.line, mistake.file.clone());
            assert_eq!(
                at,
                (code, Some(line), folder.join("properties.tsv")),
                "{mistake}"
            );
        }
        let policy = MANIFEST.replace("\tprivate\town", "\tperhaps\town");
        let mistake = compile_folder(&folder(&policy, PROPERTIES), None).unwrap_err();
        assert_eq!(
            (mistake.code, mistake.line),
            ("redistribution_refused", Some(4))
        );
        for (row, code) in [
            ("citation\t", "missing_citation"),
            ("license\t", "missing_license"),
            ("material\t", "material_not_named"),
        ] {
            let kept = MANIFEST.lines().filter(|line| !line.starts_with(row));
            let manifest: String = kept.flat_map(|line| [line, "\n"]).collect();
            let mistake = compile_folder(&folder(&manifest, PROPERTIES), None).unwrap_err();
            assert_eq!(mistake.code, code, "{mistake}");
            assert!(mistake.line.is_some(), "{mistake}");
        }
    }
}
