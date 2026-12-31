//! Files that an assembly or a cooling project names, found beside it.
//!
//! An assembly names its material and interface cards. A cooling project pins its cards and its geometry by content
//! hash, and states the geometry's unit. When the command line leaves them out, `run` looks for them in the file's own
//! folder, in `packs` inside it and in `packs` next to it. It also looks for cards in `materials` beside
//! the executable or under the working directory. Inside a source checkout the example packs are the last place
//! searched. Only files the input names are used, so the run has the identity an explicit command line gives.

use std::collections::BTreeSet;
use std::io::Read as _;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use fs_blake3::ContentHash;
use fs_fsim::{MAX_PACK_BYTES, PackCatalog, PackEntry};
use fs_ledger::{
    ControlledVisibleOpPage, EdgeRole, Ledger, LedgerError, MAIN_BRANCH, MAX_VISIBLE_OP_PAGE_ROWS,
};

use crate::cards::CardPackKind;

/// The most combinations of like-named cards that are tried on one assembly.
const MAX_TRIALS: usize = 64;
/// The largest geometry file that is read to compare its hash.
const MAX_GEOMETRY_BYTES: u64 = 256 * 1024 * 1024;
const PACK_EXTENSIONS: &[&str] = &["fsmcdpk", "fsmatpk", "fsintpk", "pack"];

/// A card pack that the input names.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Card {
    /// The name or the hash the input gives.
    pub(crate) name: String,
    pub(crate) kind: CardPackKind,
    pub(crate) path: PathBuf,
    /// Other packs found that answer to the same name.
    pub(crate) others: Vec<PathBuf>,
    /// A file beside the input that has this name and from which no card of this name could be read, when the
    /// card had to come from a library.
    pub(crate) passed_over: Option<PathBuf>,
}

/// The geometry of a project, in the order the project lists it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub(crate) sources: Vec<PathBuf>,
    pub(crate) unit: String,
}

fn nearby_folders(input: &Path) -> [PathBuf; 3] {
    let folder = match input.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    [
        folder.to_path_buf(),
        folder.join("packs"),
        folder.join("../packs"),
    ]
}

/// The files with one of these extensions in the folders beside `input`, in a fixed order.
fn files(input: &Path, extensions: &[&str]) -> Vec<PathBuf> {
    files_in(nearby_folders(input), extensions)
}

fn files_in(folders: impl IntoIterator<Item = PathBuf>, extensions: &[&str]) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for folder in folders {
        let mut here: Vec<PathBuf> = std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .filter_map(|entry| Some(entry.ok()?.path()))
            .map(|path| path.strip_prefix(".").map(Path::to_owned).unwrap_or(path))
            .filter(|path| {
                path.extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| {
                        extensions
                            .iter()
                            .any(|wanted| extension.eq_ignore_ascii_case(wanted))
                    })
            })
            .collect();
        here.sort();
        found.append(&mut here);
    }
    found
}

/// Every quoted string outside a `;` comment. An input quotes the cards it names.
fn quoted(text: &str) -> BTreeSet<&str> {
    let mut names = BTreeSet::new();
    let mut start = None;
    let mut comment = false;
    let mut escaped = false;
    for (at, byte) in text.bytes().enumerate() {
        match (start, byte) {
            (None, b'\n') => comment = false,
            (None, _) if comment => {}
            (None, b';') => comment = true,
            (None, b'"') => start = Some(at + 1),
            (Some(_), _) if escaped => escaped = false,
            (Some(_), b'\\') => escaped = true,
            (Some(from), b'"') => {
                names.insert(&text[from..at]);
                start = None;
            }
            _ => {}
        }
    }
    names
}

struct Pack {
    path: PathBuf,
    kind: CardPackKind,
    entry: PackEntry,
}

// A .pack in a mixed catalog can hold unbound properties, a species or a
// model. None is a card. Unknown or damaged card headers still get reported.
fn other_family(bytes: &[u8]) -> bool {
    matches!(
        bytes.get(..8),
        Some(b"FSMATPK\0" | b"FSSPCPK\0" | b"FSMODPK\0")
    )
}

/// Whether this file is called `name` and holds property tables without a material state, which no part can use.
fn holds_only_properties(path: &Path, name: &str) -> bool {
    let mut family = [0; 8];
    path.file_stem().is_some_and(|stem| stem == name)
        && std::fs::File::open(path)
            .and_then(|mut file| file.read_exact(&mut family))
            .is_ok()
        && family == *b"FSMATPK\0"
}

fn read_pack(path: &Path) -> Result<PackCatalog, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    if meta.len() > MAX_PACK_BYTES as u64 {
        return Err(format!("pack exceeds {MAX_PACK_BYTES} bytes"));
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if other_family(&bytes) {
        return Ok(PackCatalog::default());
    }
    PackCatalog::from_raw_bytes(&[&bytes]).map_err(|e| e.what)
}

fn packs(
    paths: Vec<PathBuf>,
    wanted: impl Fn(&PackEntry) -> bool,
    warnings: &mut Vec<String>,
) -> Vec<Pack> {
    let mut packs: Vec<Pack> = Vec::new();
    for path in paths {
        let catalog = match read_pack(&path) {
            Ok(catalog) => catalog,
            Err(reason) => {
                warnings.push(format!(
                    "found `{}` but cannot read it: {reason}",
                    path.display()
                ));
                continue;
            }
        };
        let materials = catalog
            .materials()
            .iter()
            .map(|e| (CardPackKind::Material, e));
        let interfaces = catalog
            .interfaces()
            .iter()
            .map(|e| (CardPackKind::Interface, e));
        for (kind, entry) in materials.chain(interfaces) {
            if wanted(entry) && packs.iter().all(|pack| pack.entry.card != entry.card) {
                packs.push(Pack {
                    path: path.clone(),
                    kind,
                    entry: entry.clone(),
                });
            }
        }
    }
    packs
}

/// Look beside the installed program first, then in the working directory.
fn material_folders() -> Vec<PathBuf> {
    let mut folders = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && let Ok(folder) = dir.join("materials").canonicalize()
    {
        folders.push(folder);
    }
    if let Ok(folder) = Path::new("materials").canonicalize()
        && !folders.contains(&folder)
    {
        folders.push(folder);
    }
    folders
}

/// Files for `discover` when no explicit packs were given. All five families can contribute.
pub(crate) fn installed_packs() -> Vec<PathBuf> {
    catalog_files(material_folders())
}

/// The `catalog` of a release, beside the program and under the working directory.
fn catalogs() -> impl Iterator<Item = PathBuf> {
    let program = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.to_path_buf()));
    [program, Some(PathBuf::from("."))]
        .into_iter()
        .flatten()
        .map(|folder| folder.join("catalog"))
}

/// Files for a search by value: the installed packs, then the catalog.
pub(crate) fn searched_packs() -> Vec<PathBuf> {
    catalog_files(material_folders().into_iter().chain(catalogs()))
}

/// Files of the catalog whose names, without the ending, pass `fits`. None of them is read.
pub(crate) fn catalog_called(fits: impl Fn(&str) -> bool) -> Vec<(String, PathBuf)> {
    catalog_files(catalogs())
        .into_iter()
        .filter_map(|path| Some((path.file_stem()?.to_str()?.to_owned(), path)))
        .filter(|(name, _)| fits(name))
        .collect()
}

pub(crate) fn catalog_files(folders: impl IntoIterator<Item = PathBuf>) -> Vec<PathBuf> {
    files_in(
        folders,
        &[
            "fsmcdpk", "fsmatpk", "fsintpk", "fsmodpk", "fsspcpk", "pack",
        ],
    )
}

/// Material cards for a short description. Read one at a time, nearest first.
pub(crate) fn material_packs(input: &Path) -> impl Iterator<Item = (PathBuf, Vec<u8>)> {
    let extensions = &["fsmcdpk", "fsmatpk", "pack"];
    files(input, extensions)
        .into_iter()
        .chain(files_in(material_folders(), extensions))
        .filter(|path| {
            std::fs::metadata(path)
                .is_ok_and(|meta| meta.is_file() && meta.len() <= MAX_PACK_BYTES as u64)
        })
        .filter_map(|path| std::fs::read(&path).ok().map(|bytes| (path, bytes)))
        .filter(|(_, bytes)| !other_family(bytes) && !bytes.starts_with(b"FSINTPK\0"))
}

/// The material cards of a release's `catalog` folder whose file names pass `fits`, each name once. The folder lies beside the
/// input, beside the program or under the working directory. Its joints are left out, and its property tables, which have no
/// material state, unless `tables`.
pub(crate) fn catalog_cards(
    input: &Path,
    tables: bool,
    fits: impl Fn(&str) -> bool,
) -> Vec<(String, Vec<u8>)> {
    let [beside, ..] = nearby_folders(input);
    let program = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.to_path_buf()));
    let folders = [Some(beside), program, Some(PathBuf::from("."))]
        .into_iter()
        .flatten()
        .map(|folder| folder.join("catalog"));
    let mut cards: Vec<(String, Vec<u8>)> = Vec::new();
    for path in files_in(folders, &["fsmcdpk"]) {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !fits(name) || cards.iter().any(|(known, _)| known == name) {
            continue;
        }
        let small = std::fs::metadata(&path)
            .is_ok_and(|meta| meta.is_file() && meta.len() <= MAX_PACK_BYTES as u64);
        if small
            && let Ok(bytes) = std::fs::read(&path)
            && (bytes.starts_with(b"FSMCDPK\0") || tables && bytes.starts_with(b"FSMATPK\0"))
        {
            cards.push((name.to_owned(), bytes));
        }
    }
    cards
}

/// The card packs that an assembly names.
///
/// Two packs can answer to one name, as a material's plain card and its variant with a sensible-heat law do. The card
/// with the shortest state name, the plain one, is taken, unless `sets_up` says that the assembly can only be set up
/// with another; [`Card::others`] keeps the ones not taken.
pub(crate) fn assembly_cards(
    input: &Path,
    text: &str,
    sets_up: impl Fn(&PackCatalog) -> bool,
    warnings: &mut Vec<String>,
) -> Vec<Card> {
    let mut folders = material_folders();
    if let Ok(path) = std::path::absolute(input)
        && let Some(root) = path
            .ancestors()
            .find(|dir| dir.join("crates/fs-cli/Cargo.toml").is_file())
    {
        folders.push(root.join("examples/assemblies/packs"));
        folders.push(root.join("examples/contact-pair"));
    }
    assembly_cards_in(input, text, folders, sets_up, warnings)
}

fn assembly_cards_in(
    input: &Path,
    text: &str,
    folders: impl IntoIterator<Item = PathBuf>,
    sets_up: impl Fn(&PackCatalog) -> bool,
    warnings: &mut Vec<String>,
) -> Vec<Card> {
    let names = quoted(text);
    // Keep only matching bytes. Each name uses the first location that has it,
    // so installing an unrelated pack cannot replace a card beside the file.
    let nearby = nearby_folders(input);
    let mut seen: BTreeSet<_> = nearby
        .iter()
        .filter_map(|dir| dir.canonicalize().ok())
        .collect();
    let libraries = folders
        .into_iter()
        .filter_map(|dir| dir.canonicalize().ok())
        .filter(|dir| seen.insert(dir.clone()))
        .map(|dir| files_in([dir], PACK_EXTENSIONS));
    let wanted = |entry: &PackEntry| names.iter().any(|name| entry.answers_to(name));
    let sources: Vec<_> = std::iter::once(files_in(nearby, PACK_EXTENSIONS))
        .chain(libraries)
        .map(|paths| packs(paths, wanted, warnings))
        .collect();
    // For each name, the packs that answer to it, the plain card first.
    let mut named: Vec<(&str, Vec<&Pack>)> = Vec::new();
    for &name in &names {
        for kind in [CardPackKind::Material, CardPackKind::Interface] {
            let Some(mut answers) = sources
                .iter()
                .map(|source| {
                    source
                        .iter()
                        .filter(|pack| pack.kind == kind && pack.entry.answers_to(name))
                        .collect::<Vec<_>>()
                })
                .find(|answers| !answers.is_empty())
            else {
                continue;
            };
            answers.sort_by(|a, b| {
                let key = |pack: &Pack| (pack.entry.identity.len(), pack.entry.identity.clone());
                key(a).cmp(&key(b))
            });
            named.push((name, answers));
        }
    }
    let beside = files_in(nearby_folders(input), PACK_EXTENSIONS);
    for name in names {
        if named.iter().any(|(known, _)| *known == name) {
            continue;
        }
        if let Some(path) = beside.iter().find(|path| holds_only_properties(path, name)) {
            warnings.push(format!(
                "`{}` holds property tables and names no material state, so no part can use it. Add a row to its \
                 manifest.tsv, with tabs between the words `material`, the name, `solid` (or its phase) and how it was \
                 made. Then compile it again",
                path.display()
            ));
        }
    }
    let taken = choose(&named, sets_up);
    let mut cards: Vec<Card> = Vec::new();
    for ((name, answers), taken) in named.iter().zip(taken) {
        let pack = answers[taken];
        if cards.iter().any(|card| card.path == pack.path) {
            continue;
        }
        cards.push(Card {
            name: (*name).to_owned(),
            kind: pack.kind,
            path: pack.path.clone(),
            others: answers
                .iter()
                .filter(|other| other.path != pack.path)
                .map(|other| other.path.clone())
                .collect(),
            passed_over: beside
                .iter()
                .find(|path| path.file_stem().is_some_and(|stem| stem == *name))
                .filter(|_| !beside.contains(&pack.path))
                .cloned(),
        });
    }
    cards
}

/// Which answer to take for each name: the first, unless only another combination sets the assembly up.
fn choose(named: &[(&str, Vec<&Pack>)], sets_up: impl Fn(&PackCatalog) -> bool) -> Vec<usize> {
    let plain = vec![0; named.len()];
    let combinations = named.iter().fold(1usize, |all, (_, answers)| {
        all.saturating_mul(answers.len())
    });
    if combinations == 1 {
        return plain;
    }
    (0..combinations.min(MAX_TRIALS))
        .map(|mut trial| {
            named
                .iter()
                .map(|(_, answers)| {
                    let taken = trial % answers.len();
                    trial /= answers.len();
                    taken
                })
                .collect::<Vec<usize>>()
        })
        .find(|taken| {
            let bytes: Vec<&[u8]> = named
                .iter()
                .zip(taken)
                .map(|((_, answers), &at)| answers[at].entry.bytes.as_slice())
                .collect();
            PackCatalog::from_raw_bytes(&bytes).is_ok_and(|catalog| sets_up(&catalog))
        })
        .unwrap_or(plain)
}

/// The card packs that a cooling project pins by content hash.
pub(crate) fn project_cards(input: &Path, text: &str) -> Vec<Card> {
    let hashes: BTreeSet<&str> = quoted(text)
        .into_iter()
        .filter(|name| name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect();
    if hashes.is_empty() {
        return Vec::new();
    }
    let mut paths = files(input, PACK_EXTENSIONS);
    paths.extend(files_in(material_folders(), PACK_EXTENSIONS));
    let pinned = |entry: &PackEntry| hashes.contains(entry.card.to_hex().as_str());
    packs(paths, pinned, &mut Vec::new())
        .into_iter()
        .map(|pack| Card {
            name: pack.entry.card.to_hex(),
            kind: pack.kind,
            path: pack.path,
            others: Vec::new(),
            passed_over: None,
        })
        .collect()
}

/// The geometry files that a cooling project pins by content hash, and the unit its assignments state for them.
///
/// `None` when the project lists no mesh, when one of them is not beside the project, or when the project does not
/// state one unit for all of them; `import` then has to be told. A STEP file is one of these: its import takes a root
/// entity and a mesh size that the project does not state.
pub(crate) fn project_geometry(input: &Path, spec: &fs_project::ProjectSpec) -> Option<Geometry> {
    let rows = spec.geometry.as_deref().filter(|rows| !rows.is_empty())?;
    let units: BTreeSet<&str> = spec
        .assignments
        .iter()
        .flatten()
        .map(|assignment| assignment.length_unit.as_str())
        .collect();
    let mut units = units.into_iter();
    let (Some(unit), None) = (units.next(), units.next()) else {
        return None;
    };
    let mut sources = Vec::with_capacity(rows.len());
    for row in rows {
        if row.format.eq_ignore_ascii_case("step") {
            return None;
        }
        let source = files(input, &[row.format.as_str()])
            .into_iter()
            .find(|path| {
                std::fs::metadata(path)
                    .is_ok_and(|meta| meta.is_file() && meta.len() <= MAX_GEOMETRY_BYTES)
                    && std::fs::read(path).is_ok_and(|bytes| fnv1a64(&bytes) == row.source_hash)
            })?;
        sources.push(source);
    }
    Some(Geometry {
        sources,
        unit: unit.to_owned(),
    })
}

/// Whether this ledger holds a completed geometry import of this project. That import, with the settings it was given,
/// is the one the solver uses.
///
/// # Errors
/// The ledger exists and cannot be read.
pub(crate) fn is_imported(ledger: &Path, project: ContentHash) -> Result<bool, LedgerError> {
    let Some(path) = ledger.to_str().filter(|_| ledger.is_file()) else {
        return Ok(false);
    };
    let ledger = Ledger::open(path)?;
    let project = project.to_hex();
    let mut cursor = None;
    loop {
        let page = match ledger.visible_op_ids_page_controlled(
            MAIN_BRANCH,
            cursor,
            MAX_VISIBLE_OP_PAGE_ROWS,
            |_| ControlFlow::<()>::Continue(()),
        )? {
            ControlledVisibleOpPage::Complete(page) => page,
            ControlledVisibleOpPage::Break { .. } => return Ok(false),
        };
        for id in page.op_ids {
            let finished = ledger.op(id)?.is_some_and(|op| {
                op.outcome.as_deref() == Some("ok")
                    && op.ir.contains(crate::import::IMPORT_IR_SCHEMA)
            });
            if !finished {
                continue;
            }
            for edge in ledger.op_artifact_edges_bounded(id, 1024)?.edges {
                let summary = edge.role == EdgeRole::Out
                    && ledger
                        .artifact_info(&edge.artifact)?
                        .is_some_and(|info| info.kind == "geometry-import-run-receipt");
                if summary
                    && ledger
                        .get_artifact(&edge.artifact)?
                        .is_some_and(|bytes| String::from_utf8_lossy(&bytes).contains(&project))
                {
                    return Ok(true);
                }
            }
        }
        cursor = page.next_cursor;
        if cursor.is_none() {
            return Ok(false);
        }
    }
}

/// The hash that a project's geometry row and an `fs-io` import receipt give raw source bytes.
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn scene(name: &str) -> (PathBuf, String) {
        let path = root().join("examples/assemblies").join(name);
        let text = std::fs::read_to_string(&path).unwrap();
        (path, text)
    }

    fn cards(name: &str) -> Vec<(String, String, usize)> {
        let (path, text) = scene(name);
        assembly_cards(
            &path,
            &text,
            |catalog| crate::assembly_run::set_up(text.as_bytes(), catalog).is_ok(),
            &mut Vec::new(),
        )
        .into_iter()
        .map(|card| {
            let file = card
                .path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            (card.name, file, card.others.len())
        })
        .collect()
    }

    #[test]
    fn strings_in_comments_are_not_names() {
        let text = "; \"a\"\n(part \"b\" :note \"say \\\"c\\\"\") ; it's \"d\"\n\"e\"";
        assert_eq!(
            quoted(text).into_iter().collect::<Vec<_>>(),
            ["b", "e", "say \\\"c\\\""]
        );
    }

    #[test]
    fn a_name_two_cards_answer_to_takes_the_one_the_scene_can_use() {
        let aluminum = "aluminum-pure-nbs-c447".to_owned();
        // Constant heat capacity: the plain card.
        assert!(cards("two_body_conduction.fsim").contains(&(
            aluminum.clone(),
            "aluminum-pure-thermal-nbs-c447.fsmcdpk".to_owned(),
            1
        )));
        // A cell on the thermal timeline: only the card with the sensible-heat law sets it up.
        assert!(cards("shear_film_pair.fsim").contains(&(
            aluminum,
            "aluminum-pure-nbs-c447-sensible-heat.fsmcdpk".to_owned(),
            1
        )));
    }

    #[test]
    fn nothing_is_taken_that_the_scene_does_not_name() {
        assert_eq!(
            cards("block_on_belt.fsim")
                .into_iter()
                .map(|(_, file, _)| file)
                .collect::<Vec<_>>(),
            [
                "katsivardi-2025-pla-metal-dry-air-interface.fsintpk",
                "steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
            ]
        );
        let path = root().join("examples/assemblies/not-there.fsim");
        assert!(
            assembly_cards(&path, "(assembly \"no cards\")", |_| true, &mut Vec::new()).is_empty()
        );
    }

    #[test]
    fn a_pack_without_a_material_state_is_named_with_the_row_it_lacks() {
        let folder = std::env::temp_dir().join(format!("frankensim-beside-{}", std::process::id()));
        std::fs::create_dir_all(folder.join("packs")).unwrap();
        let input = folder.join("scene.fsim");
        std::fs::write(folder.join("packs/my-alloy.fsmcdpk"), b"FSMATPK\0rows").unwrap();
        let warnings = |text: &str| {
            let mut warnings = Vec::new();
            let cards = assembly_cards_in(&input, text, [], |_| true, &mut warnings);
            assert!(cards.is_empty(), "{cards:?}");
            warnings
        };
        let said = warnings("(part \"a\" :material \"my-alloy\")");
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("my-alloy.fsmcdpk"), "{said:?}");
        assert!(said[0].contains("names no material state"), "{said:?}");
        // A pack that the scene does not name is nobody's business.
        assert!(warnings("(part \"a\" :material \"another\")").is_empty());
    }

    #[test]
    fn a_card_from_a_library_names_the_file_beside_the_scene_that_it_replaces() {
        let folder = std::env::temp_dir().join(format!("frankensim-passed-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let input = folder.join("scene.fsim");
        let text = "(part \"a\" :material \"aluminum-pure-nbs-c447\")";
        let library = root().join("examples/assemblies/packs");
        let found = || {
            let mut warnings = Vec::new();
            assembly_cards_in(&input, text, [library.clone()], |_| true, &mut warnings)
        };
        let cards = found();
        assert_eq!(cards.len(), 1, "{cards:?}");
        assert_eq!(cards[0].passed_over, None);
        // The user's own card, cut short: the library's stands in for it, and that is said.
        let own = folder.join("aluminum-pure-nbs-c447.fsmcdpk");
        std::fs::write(&own, b"FSMCDPK\0cut").unwrap();
        let cards = found();
        assert_eq!(cards.len(), 1, "{cards:?}");
        let passed_over = cards[0].passed_over.as_ref().unwrap();
        assert_eq!(passed_over.file_name(), own.file_name(), "{cards:?}");
        assert_ne!(*passed_over, cards[0].path);
    }

    #[test]
    fn a_fryer_away_from_the_repository_finds_its_materials_and_pinned_joint() {
        let fryer = root().join(
            "data/kitchens/descriptions/commercial-deep-fryers/f1361_electric_fryer_17kw_50lb.fsim",
        );
        let text = std::fs::read_to_string(&fryer).unwrap();
        let away = std::env::temp_dir().join("frankensim-nothing-here/fryer.fsim");
        let materials = root()
            .join("examples/assemblies/packs")
            .canonicalize()
            .unwrap();
        let joints = root().join("examples/contact-pair").canonicalize().unwrap();
        let cards = assembly_cards_in(
            &away,
            &text,
            [materials.clone(), joints.clone()],
            |packs| crate::assembly_run::set_up(text.as_bytes(), packs).is_ok(),
            &mut Vec::new(),
        );
        assert_eq!(cards.len(), 4, "{cards:?}");
        let joint = joints.join("cold-hot.fsintpk");
        let oil = materials.join("shell-heat-transfer-oil-s2-2011.fsmcdpk");
        assert!(cards.iter().any(|c| c.path == joint));
        assert!(cards.iter().any(|c| c.path == oil));
        let bytes: Vec<_> = cards
            .iter()
            .map(|c| std::fs::read(&c.path).unwrap())
            .collect();
        let sources: Vec<_> = bytes.iter().map(Vec::as_slice).collect();
        let catalog = PackCatalog::from_raw_bytes(&sources).unwrap();
        crate::assembly_run::set_up(text.as_bytes(), &catalog).unwrap();
        // The same input in the checkout finds the same packs without an installation.
        assert_eq!(
            assembly_cards(&fryer, &text, |_| true, &mut Vec::new()),
            cards
        );
    }

    #[test]
    fn every_shipped_assembly_is_set_up_with_the_cards_beside_it() {
        let mut names: Vec<String> = std::fs::read_dir(root().join("examples/assemblies"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".fsim"))
            .collect();
        names.sort();
        assert!(names.len() >= 37, "{} scenes", names.len());
        let mut wrong = Vec::new();
        for name in &names {
            let (path, text) = scene(name);
            let set_up =
                |catalog: &PackCatalog| crate::assembly_run::set_up(text.as_bytes(), catalog);
            let cards = assembly_cards(
                &path,
                &text,
                |catalog| set_up(catalog).is_ok(),
                &mut Vec::new(),
            );
            let bytes: Vec<Vec<u8>> = cards
                .iter()
                .map(|card| std::fs::read(&card.path).unwrap())
                .collect();
            let bytes: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
            let done = PackCatalog::from_raw_bytes(&bytes)
                .map_err(|refusal| format!("{refusal:?}"))
                .and_then(|catalog| set_up(&catalog));
            if let Err(why) = done {
                let files: Vec<_> = cards
                    .iter()
                    .filter_map(|card| card.path.file_name())
                    .collect();
                wrong.push(format!("{name} with {files:?}: {why}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn a_project_gets_its_pinned_geometry_card_and_unit() {
        let path = root().join("examples/contact-pair/contact-pair.fsim");
        let text = std::fs::read_to_string(&path).unwrap();
        let decoded = fs_project::parse_sexpr_migrating(&text).unwrap().decoded;
        let geometry = project_geometry(&path, &decoded.spec).unwrap();
        let name = |path: &PathBuf| path.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(
            geometry.sources.iter().map(name).collect::<Vec<_>>(),
            ["cold-body.stl", "hot-body.stl"]
        );
        assert_eq!(geometry.unit, "m");
        let mut cards: Vec<String> = project_cards(&path, &text)
            .iter()
            .map(|card| name(&card.path))
            .collect();
        cards.sort();
        assert_eq!(cards, ["aa6061.fsmcdpk", "cold-hot.fsintpk"]);
        // A project somewhere else has nothing beside it.
        let elsewhere = std::env::temp_dir().join("frankensim-nothing-here/x.fsim");
        assert_eq!(project_geometry(&elsewhere, &decoded.spec), None);
        assert!(project_cards(&elsewhere, &text).is_empty());
    }
}
