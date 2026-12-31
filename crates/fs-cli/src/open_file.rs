//! `frankensim run <file>`: recognise what a file holds and call the command that solves it.
//!
//! A JSON file's schema, the first clause of a `.fsim` file or the step of a finite-element deck picks the command
//! that owns it, one row of [`KINDS`] for the first two. The command line is then
//! rewritten into that command's own grammar and parsed as if it had been typed, so the answer is that command's
//! answer. Nothing is computed here. A ledger that is not named is [`DEFAULT_LEDGER`] in the working directory, and
//! the cards and the geometry an input names are looked for beside it ([`crate::beside`]).

use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use fs_ir::{Node, NodeKind};

use crate::beside::{self, Card};
use crate::json_read::JsonValue;
use crate::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA;
use crate::static_deck::Procedure;
use crate::{
    CommandOutput, Diagnostic, OutputMode, assembly_run, exit, frankenscript, inject_json_field,
    push_json_string, refusal,
};

/// The ledger a command uses when none is named.
pub(crate) const DEFAULT_LEDGER: &str = "frankensim.db";
/// The most this module reads to recognise a file; each command keeps its own smaller limit.
const MAX_LOOK_BYTES: u64 = 16 * 1024 * 1024;

/// How the command that owns a file takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Takes {
    /// `run` solves it itself: `run <file> <ledger.db>`.
    Run,
    /// `<verb> <file> <ledger.db>`.
    Ledger,
    /// `<verb> <file> --ledger <ledger.db>`.
    LedgerFlag,
    /// `<verb> <file> <folder> --ledger <ledger.db>`: the results are files in a folder.
    Folder,
    /// `discover <file>` can search the installed cards without a ledger argument.
    Catalog,
    /// `<verb> <file> [options]`: the command keeps nothing in a ledger.
    Alone,
    /// More than this one file: the whole command, with `FILE` where it goes.
    More(&'static str),
    /// Data that is read or graded, and not a problem to solve: what to do with it.
    Data(&'static str),
}

/// One kind of file.
#[derive(Debug)]
struct Kind {
    /// The `schema` (or `schema_id`) of a JSON file, or the first clause of a `.fsim` file.
    name: &'static str,
    what: &'static str,
    verb: &'static [&'static str],
    takes: Takes,
    /// Fields every such JSON file has. They name the nearest kind when a file's schema is missing or unknown.
    fields: &'static [&'static str],
}

const fn kind(
    name: &'static str,
    what: &'static str,
    verb: &'static [&'static str],
    takes: Takes,
) -> Kind {
    Kind {
        name,
        what,
        verb,
        takes,
        fields: &[],
    }
}

const SYSTEM_FIELDS: &[&str] = &["duration_s", "step_s", "elements", "connections"];
const LAYERED_BOARD: &str = "frankensim.electrothermal.layers.v1";

/// Every kind of file this program knows by name.
const KINDS: &[Kind] = &[
    kind("assembly", "an assembly", &["run"], Takes::Run),
    kind("fsim-project", "a cooling project", &["run"], Takes::Run),
    Kind {
        name: "frankensim.system.v1",
        what: "a device scene",
        verb: &["run"],
        takes: Takes::Run,
        fields: SYSTEM_FIELDS,
    },
    kind(
        "frankensim.system.v0",
        "a device scene",
        &["run"],
        Takes::Run,
    ),
    kind(
        "frankensim.pipe-wave.v1",
        "a 1-D pipe pressure-wave scene",
        &["system"],
        Takes::LedgerFlag,
    ),
    kind(
        "frankensim.system.plane-section.v1",
        "a section with steady heat flow through it",
        &["system"],
        Takes::LedgerFlag,
    ),
    kind(
        "assembly-study",
        "a study of an assembly",
        &["study"],
        Takes::Ledger,
    ),
    kind("fsim-study", "a design study", &["study"], Takes::Ledger),
    kind(
        "frankensim.system-study.v1",
        "a study of a device scene",
        &["study"],
        Takes::Ledger,
    ),
    kind(
        "fsim-sdf3-study",
        "a 3-D design study",
        &["study"],
        Takes::Ledger,
    ),
    kind(
        "fsim-native-design-study",
        "a design study",
        &["study"],
        Takes::Ledger,
    ),
    kind(
        "fsim-uncertainty-study",
        "an uncertainty study",
        &["study"],
        Takes::Ledger,
    ),
    Kind {
        name: "frankensim.cooling-cht.v1",
        what: "a cooling scene",
        verb: &["cooling-cht"],
        takes: Takes::LedgerFlag,
        fields: &["size_m", "materials", "solids", "faces", "solver"],
    },
    Kind {
        name: "frankensim.cooling-network.v1",
        what: "a cooling network",
        verb: &["cooling-network"],
        takes: Takes::LedgerFlag,
        fields: &[
            "units",
            "seed",
            "budgets",
            "tolerances",
            "air",
            "hydraulics",
            "solid",
            "objective",
        ],
    },
    Kind {
        name: crate::layers_command::SCHEMA,
        what: "a wall or a pipe of several layers",
        verb: &["layers"],
        takes: Takes::LedgerFlag,
        fields: &["shape", "inside", "layers", "outside"],
    },
    Kind {
        name: LAYERED_BOARD,
        what: "a series current path over a layered heat sink",
        verb: &["electrothermal"],
        takes: Takes::LedgerFlag,
        fields: &[
            "current_a",
            "footprint_area_m2",
            "sink_temperature_k",
            "parts",
        ],
    },
    Kind {
        name: "frankensim.electrothermal.v1",
        what: "an electrothermal scene",
        verb: &["electrothermal"],
        takes: Takes::LedgerFlag,
        fields: &["cells", "cell_size_m", "materials"],
    },
    Kind {
        name: "frankensim.acnet.request.v1",
        what: "an alternating-current network",
        verb: &["acnet"],
        takes: Takes::LedgerFlag,
        fields: &[
            "frequency_hz",
            "convention",
            "reference",
            "nodes",
            "elements",
        ],
    },
    Kind {
        name: KITCHEN_RUN_REQUEST_SCHEMA,
        what: "a kitchen",
        verb: &["kitchen-run"],
        takes: Takes::Folder,
        fields: &["assembly", "operation"],
    },
    kind(
        "frankensim-kitchen-delivery-request-v1",
        "a kitchen delivery round",
        &["kitchen-delivery"],
        Takes::Folder,
    ),
    kind(
        "frankensim-kitchen-uq-spec-v1",
        "a kitchen appliance with tolerances",
        &["kitchen-uq"],
        Takes::Folder,
    ),
    kind(
        "frankensim-kitchen-cook-yield-request-v1",
        "a cooking-yield problem",
        &["kitchen-opt", "cook-yield"],
        Takes::Folder,
    ),
    kind(
        "frankensim.machine-bearing-spec.v1",
        "a machine bearing",
        &["machine-bearing"],
        Takes::More(
            "machine-bearing FILE --radial-n <N> --axial-n <N> --speed-rpm <rpm> --temp-k <K>",
        ),
    ),
    kind(
        "frankensim.cooling-network-uq.v1",
        "the uncertainty part of a cooling network",
        &["cooling-network-uq"],
        Takes::More("cooling-network-uq <network.json> FILE"),
    ),
    kind(
        "frankensim.cooling-resistance-design.v1",
        "the design part of a cooling network",
        &["cooling-network"],
        Takes::More("cooling-network resistance-design <network.json> FILE"),
    ),
    kind(
        "frankensim.cooling-component-design.v1",
        "the component-placement part of a cooling network",
        &["cooling-component-design"],
        Takes::More("cooling-component-design <network.json> FILE"),
    ),
    kind(
        "frankensim.electrothermal.transient.v1",
        "the time part of an electrothermal scene",
        &["electrothermal"],
        Takes::More("electrothermal <scene.json> --transient FILE"),
    ),
    kind(
        "frankensim.discovery.v1",
        "a material search",
        &["discover"],
        Takes::Catalog,
    ),
    kind(
        "frankensim.kitchen_changes.v1",
        "a list of changes to a kitchen",
        &["kitchen-whatif"],
        Takes::More("kitchen-whatif <kitchen.json> FILE <results folder>"),
    ),
    kind(
        "frankensim.kitchen_purchase.v1",
        "the prices of changes to a kitchen",
        &["kitchen-capex"],
        Takes::More("kitchen-capex capex-audit FILE <results folder>"),
    ),
    kind(
        "frankensim-kitchen-coldwatch-request-v1",
        "a cold-storage watch",
        &["kitchen-coldwatch"],
        Takes::More("kitchen-coldwatch FILE <temperature log.csv> <results folder>"),
    ),
    kind(
        "frankensim-kitchen-checkup-spec-v1",
        "an appliance check-up",
        &["kitchen-checkup"],
        Takes::More("kitchen-checkup FILE <readings.json> <results folder>"),
    ),
    kind(
        "frankensim-kitchen-checkup-readings-v1",
        "the readings of an appliance check-up",
        &["kitchen-checkup"],
        Takes::More("kitchen-checkup <appliance.json> FILE <results folder>"),
    ),
    kind(
        "frankensim-kitchen-service-wiring-v1",
        "the wiring of a kitchen's electrical service",
        &["kitchen-service"],
        Takes::More("kitchen-service <kitchen.json> FILE <results folder>"),
    ),
    kind(
        "frankensim-kitchen-menu-routes-v1",
        "the menu routes of a rush",
        &["kitchen-rush"],
        Takes::More("kitchen-rush <kitchen.json> <tickets.csv> FILE <results folder>"),
    ),
    kind(
        "fs.kitchen.exemplar_scenario.v1",
        "the record of a built-in kitchen scenario",
        &["kitchen-exemplars"],
        Takes::Data(
            "run the built-in scenario with `frankensim kitchen-exemplars run all`; it does not read this file",
        ),
    ),
    kind(
        "frankensim-kitchen-grade-request-v1",
        "a record that compares a kitchen model with a published test",
        &[],
        Takes::Data("the crate `tools/kitchengrade` reads it"),
    ),
];

/// A command line with its file recognised, and what to tell the user about it.
#[derive(Debug, PartialEq, Eq, Default)]
pub(crate) struct Opened {
    pub(crate) args: Vec<OsString>,
    /// A command that has to succeed first: the import of a project's geometry.
    pub(crate) first: Option<Vec<OsString>>,
    /// What was filled in, one line each.
    lines: Vec<String>,
    /// The same as fields of a JSON answer: a name and its JSON value.
    fields: Vec<(&'static str, String)>,
    /// A pack we could not decode may explain a missing card.
    unreadable_packs: Vec<String>,
}

impl Opened {
    /// Say what was filled in. Text goes to standard error, so that standard output stays the solving command's own.
    pub(crate) fn annotate(&self, mut out: CommandOutput, mode: OutputMode) -> CommandOutput {
        if !self.unreadable_packs.is_empty() && out.stderr.contains("cli-assembly-card-missing") {
            match mode {
                OutputMode::Text => {
                    for warning in &self.unreadable_packs {
                        let _ = writeln!(out.stderr, "note: {}", crate::escape_text(warning));
                    }
                }
                OutputMode::Json => {
                    let warnings: Vec<_> = self.unreadable_packs.iter().map(|w| quote(w)).collect();
                    let list = format!("[{}]", warnings.join(","));
                    inject_json_field(&mut out.stderr, "unreadable_packs", &list);
                }
            }
        }
        match mode {
            OutputMode::Text if out.exit_code != exit::USAGE => {
                for line in &self.lines {
                    let _ = writeln!(out.stderr, "note: {line}");
                }
            }
            OutputMode::Json if out.stdout.trim_start().starts_with('{') => {
                for (name, value) in &self.fields {
                    inject_json_field(&mut out.stdout, name, value);
                }
            }
            _ => {}
        }
        out
    }

    fn say_default_ledger(&mut self) {
        self.lines.push(format!(
            "no ledger was named, so this uses ./{DEFAULT_LEDGER}"
        ));
        self.fields.push(("default_ledger", quote(DEFAULT_LEDGER)));
    }

    fn assembly_cards(&mut self, file: &Path, text: &str) -> Vec<Card> {
        let cards = beside::assembly_cards(
            file,
            text,
            |catalog| assembly_run::set_up(text.as_bytes(), catalog).is_ok(),
            &mut self.unreadable_packs,
        );
        self.add_cards(&cards);
        cards
    }

    /// Fill in the card packs that the input names.
    fn add_cards(&mut self, cards: &[Card]) {
        if cards.is_empty() {
            return;
        }
        let mut rows = Vec::with_capacity(cards.len());
        for card in cards {
            self.args.push(card.kind.flag().into());
            self.args.push(card.path.clone().into());
            let mut line = format!("card `{}` is {}", card.name, card.path.display());
            if !card.others.is_empty() {
                let _ = write!(line, "; {} has that name too", list(&card.others));
            }
            if let Some(path) = &card.passed_over {
                let _ = write!(
                    line,
                    "; {} is not used, because no card of that name could be read from it",
                    path.display()
                );
            }
            self.lines.push(line);
            rows.push(format!(
                "{{\"name\":{},\"pack\":{},\"same_name\":{},\"passed_over\":{}}}",
                quote(&card.name),
                quote(&card.path.to_string_lossy()),
                quote_all(&card.others),
                card.passed_over
                    .as_ref()
                    .map_or_else(|| "null".to_owned(), |path| quote(&path.to_string_lossy()))
            ));
        }
        self.fields
            .push(("cards_found", format!("[{}]", rows.join(","))));
    }
}

/// A JSON string.
fn quote(text: &str) -> String {
    let mut quoted = String::new();
    push_json_string(&mut quoted, text);
    quoted
}

/// A JSON list of paths.
fn quote_all(paths: &[PathBuf]) -> String {
    let quoted: Vec<String> = paths
        .iter()
        .map(|path| quote(&path.to_string_lossy()))
        .collect();
    format!("[{}]", quoted.join(","))
}

fn list(paths: &[PathBuf]) -> String {
    let names: Vec<String> = paths
        .iter()
        .map(|path| path.display().to_string())
        .collect();
    names.join(", ")
}

/// Whether a word is a file or a run, and not a flag.
fn is_operand(word: &OsStr) -> bool {
    !word.is_empty() && !word.as_encoded_bytes().starts_with(b"-")
}

/// Rewrite `run <file> [ledger] [flags]` for the command that owns the file, and fill in a ledger that was left out of
/// `run`, `run --resume`, `explain`, `report`, `compare` and `package`. Every other command line comes back unchanged.
///
/// # Errors
/// A file that no command can solve on its own: the message says what it is and what it lacks.
pub(crate) fn open(args: Vec<OsString>) -> Result<Opened, Diagnostic> {
    let (flags, words): (Vec<OsString>, Vec<OsString>) =
        args.iter().cloned().partition(|word| word == "--json");
    let operand = |at: usize| words.get(at).is_some_and(|word| is_operand(word));
    // Commands that read an existing run: where a missing ledger goes.
    let ledger_at = match words.first().and_then(|verb| verb.to_str()) {
        Some("run") if operand(1) => return open_file(&words[1..], flags),
        Some("run")
            if words.get(1).is_some_and(|flag| flag == "--resume")
                && words
                    .get(2)
                    .is_some_and(|id| id.as_encoded_bytes().starts_with(b"study-")) =>
        {
            let mut opened = Opened {
                args: flags,
                ..Opened::default()
            };
            opened.args.push("study".into());
            opened.args.extend_from_slice(&words[1..3]);
            if !operand(3) && Path::new(DEFAULT_LEDGER).is_file() {
                opened.args.push(DEFAULT_LEDGER.into());
                opened.say_default_ledger();
            }
            opened.args.extend_from_slice(&words[3..]);
            return Ok(opened);
        }
        Some("run") if words.len() == 3 && words[1] == "--resume" => Some(3),
        Some("explain" | "report") if words.len() == 2 && operand(1) => Some(2),
        Some("compare") if words.len() == 3 && operand(1) && operand(2) => Some(3),
        Some("package") if operand(1) && !operand(2) => Some(2),
        _ => None,
    };
    let Some(at) = ledger_at.filter(|_| Path::new(DEFAULT_LEDGER).is_file()) else {
        return Ok(Opened {
            args,
            ..Opened::default()
        });
    };
    let mut opened = Opened {
        args: flags,
        ..Opened::default()
    };
    opened.args.extend_from_slice(&words[..at]);
    opened.args.push(DEFAULT_LEDGER.into());
    opened.args.extend_from_slice(&words[at..]);
    opened.say_default_ledger();
    Ok(opened)
}

/// `words` is `<file> [ledger] [flags]`; `global` holds the global flags.
fn open_file(words: &[OsString], global: Vec<OsString>) -> Result<Opened, Diagnostic> {
    let file = Path::new(&words[0]);
    if let Some(diagnostic) = not_there("run", file) {
        return Err(diagnostic);
    }
    let known = recognise(file)?;
    let kind = known.unwrap_or(&KINDS[0]);
    // A second CSV after a response is a comparison table. Never open it as a ledger.
    let expected = words
        .get(1)
        .filter(|word| kind.name == RESPONSES.name && is_operand(word) && is_csv(Path::new(word)));
    let at = 1 + usize::from(expected.is_some());
    let named = words.get(at).filter(|word| is_operand(word));
    let options = &words[at + usize::from(named.is_some())..];
    let ledger = named.map_or(OsStr::new(DEFAULT_LEDGER), OsString::as_os_str);
    // A verb's own `--ledger` option may also name it.
    let own_ledger = options
        .iter()
        .any(|word| word == "--ledger" || word.as_encoded_bytes().starts_with(b"--ledger="));
    let mut opened = Opened {
        args: global.clone(),
        ..Opened::default()
    };
    opened.args.extend(kind.verb.iter().map(OsString::from));
    opened.args.push(file.into());
    opened.args.extend(expected.cloned());
    if kind.name == LAYERED_BOARD && !options.iter().any(|word| word == "--layers") {
        opened.args.push("--layers".into());
    }
    match kind.takes {
        Takes::Run | Takes::Ledger => opened.args.push(ledger.into()),
        Takes::LedgerFlag | Takes::Folder => {
            if kind.takes == Takes::Folder {
                opened.args.push(results_folder(file));
            }
            if !own_ledger {
                opened.args.push("--ledger".into());
                opened.args.push(ledger.into());
            }
        }
        Takes::Catalog => {
            if named.is_some() || !options.is_empty() {
                return Err(refuse(
                    file,
                    "a material search takes no ledger argument",
                    format!("run `frankensim discover {} [<pack>...]`", file.display()),
                ));
            }
        }
        Takes::Alone => {
            if let Some(word) = named {
                return Err(refuse(
                    file,
                    format!("`{}` goes with no {}", word.to_string_lossy(), kind.what),
                    format!("run `frankensim {} --help`", kind.verb.join(" ")),
                ));
            }
        }
        // With its options given, the command is complete.
        Takes::More(command) if !options.is_empty() && command.contains("FILE --") => {}
        Takes::More(command) => {
            return Err(refuse(
                file,
                format!(
                    "it holds {}, and that takes more than this one file",
                    kind.what
                ),
                format!(
                    "run `frankensim {}`",
                    command.replace("FILE", &file.to_string_lossy())
                ),
            ));
        }
        Takes::Data(fix) => {
            return Err(refuse(
                file,
                format!("it holds {}, not a problem to solve", kind.what),
                fix,
            ));
        }
    }
    if kind.takes == Takes::Run {
        if known.is_some() {
            fill_in(&mut opened, kind, file, Path::new(ledger), options, global);
        }
    } else {
        let command = kind.verb.join(" ");
        opened
            .lines
            .push(format!("solved by `frankensim {command}`"));
        opened.fields.push(("solved_by", quote(&command)));
    }
    if named.is_none()
        && !own_ledger
        && !matches!(kind.takes, Takes::More(_) | Takes::Catalog | Takes::Alone)
    {
        opened.say_default_ledger();
    }
    opened.args.extend_from_slice(options);
    Ok(opened)
}

/// Fill in the cards and the geometry that an assembly or a cooling project names, when the command line gives none.
fn fill_in(
    opened: &mut Opened,
    kind: &Kind,
    file: &Path,
    ledger: &Path,
    options: &[OsString],
    global: Vec<OsString>,
) {
    let Some(text) = look(file) else {
        return;
    };
    let cards_given = options
        .iter()
        .any(|word| word == "--materials" || word == "--interfaces");
    if kind.name == "assembly" && !cards_given {
        opened.assembly_cards(file, &text);
    }
    if kind.name == "assembly"
        && options.iter().all(|word| word != "--analysis")
        && let Some(part) = steady_only_part(&text)
    {
        opened
            .args
            .extend(["--analysis", "stationary"].map(OsString::from));
        opened.lines.push(format!(
            "part `{part}` has only a steady solution, so this uses --analysis stationary"
        ));
        opened.fields.push(("steady_because_of", quote(&part)));
    }
    if kind.name != "fsim-project" {
        return;
    }
    if !cards_given {
        opened.add_cards(&beside::project_cards(file, &text));
    }
    let decoded = fs_project::parse_file(&text, text.trim_start().starts_with('{'));
    // `run` explains a project or a ledger that cannot be read.
    let Ok(decoded) = decoded else {
        return;
    };
    if beside::is_imported(ledger, decoded.hash()).unwrap_or(true) {
        return;
    }
    if let Some(geometry) = beside::project_geometry(file, &decoded.spec) {
        let mut import = global;
        import.push("import".into());
        import.push(file.into());
        import.extend(geometry.sources.iter().map(OsString::from));
        import.push(ledger.into());
        import.extend(
            ["--unit", geometry.unit.as_str(), "--max-hole-edges", "0"].map(OsString::from),
        );
        opened.first = Some(import);
        opened.lines.push(format!(
            "imported {} in {}, the unit the project states",
            list(&geometry.sources),
            geometry.unit
        ));
        opened.fields.push((
            "geometry_imported",
            format!(
                "{{\"files\":{},\"unit\":{}}}",
                quote_all(&geometry.sources),
                quote(&geometry.unit)
            ),
        ));
        return;
    }
    let rows = decoded.spec.geometry.as_deref().unwrap_or_default();
    if rows.is_empty() {
        return;
    }
    let sources: Vec<String> = rows
        .iter()
        .map(|row| format!("<{}.{}>", row.role, row.format))
        .collect();
    let settings = if rows
        .iter()
        .any(|row| row.format.eq_ignore_ascii_case("step"))
    {
        "--step-root <entity number> --target-h <mesh size>"
    } else {
        "--max-hole-edges 0"
    };
    let command = format!(
        "frankensim import {} {} {} --unit <unit> {settings}",
        file.display(),
        sources.join(" "),
        ledger.display()
    );
    opened.lines.push(format!(
        "the project's geometry has to be imported first: `{command}`"
    ));
    opened.fields.push(("import_first", quote(&command)));
}

/// The first purely thermal part of an assembly that states one steady conductance, `(one-d-field 1)`. A run admits it
/// for a stationary analysis only.
fn steady_only_part(text: &str) -> Option<String> {
    let scene = if text.trim_start().starts_with(['{', '[']) {
        fs_ir::json::parse(text)
    } else {
        fs_ir::sexpr::parse(text)
    }
    .ok()?;
    scene.items()?.iter().find_map(|clause| {
        let words = clause.items().filter(|_| clause.head() == Some("part"))?;
        let value = |name: &str| {
            let at = words
                .iter()
                .position(|word| matches!(&word.kind, NodeKind::Keyword(key) if key == name))?;
            words.get(at + 1)
        };
        let conductance = |rung: &Node| {
            rung.head() == Some("one-d-field")
                && rung
                    .items()
                    .and_then(|items| items.get(1))
                    .is_some_and(|cells| matches!(cells.kind, NodeKind::Int(1)))
        };
        let fidelity = value("fidelity")?;
        let steady = conductance(fidelity)
            || (fidelity.head() == Some("ladder") && fidelity.items()?.iter().any(conductance));
        let physics = value("physics")?;
        let NodeKind::Str(name) = &words.get(1)?.kind else {
            return None;
        };
        (steady && physics.head() == Some("thermal") && physics.items()?.len() == 1)
            .then(|| name.clone())
    })
}

/// `kitchen.request.json` puts its results in `kitchen-results`.
fn results_folder(file: &Path) -> OsString {
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    let stem = name
        .split('.')
        .next()
        .filter(|stem| !stem.is_empty())
        .unwrap_or("kitchen");
    format!("{stem}-results").into()
}

fn refuse(file: &Path, message: impl Into<String>, fix: impl Into<String>) -> Diagnostic {
    let name = file.display().to_string();
    Diagnostic::new(
        "run",
        "cli-run-file-kind",
        format!("cannot run `{name}`: {}", message.into()),
        fix,
    )
    .with_subject(name)
}

/// What to say when no file has this name: which files the folder does hold, the most similar names first.
fn not_there(command: &'static str, file: &Path) -> Option<Diagnostic> {
    let name = file.to_string_lossy();
    let (message, folder) = match std::fs::metadata(file) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            (format!("there is no file `{name}`"), file.parent()?)
        }
        Ok(meta) if meta.is_dir() => (format!("`{name}` is a folder, not a file"), file),
        _ => return None,
    };
    let here = folder.as_os_str().is_empty();
    let wanted = file.file_name().unwrap_or_default().to_string_lossy();
    let alike = |other: &str| {
        let pairs = wanted.chars().zip(other.chars());
        pairs.take_while(|(a, b)| a.eq_ignore_ascii_case(b)).count()
    };
    let mut others: Vec<String> = std::fs::read_dir(if here { Path::new(".") } else { folder })
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().is_file())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|other| is_input_name(Path::new(other)))
        .collect();
    others.sort_by(|a, b| alike(b).cmp(&alike(a)).then_with(|| a.cmp(b)));
    let fix = if others.is_empty() {
        "`frankensim new heatsink my-heatsink.txt` writes a file to start from".to_owned()
    } else {
        let more = match others.len().saturating_sub(5) {
            0 => String::new(),
            more => format!(" and {more} more"),
        };
        others.truncate(5);
        let place = if here {
            "this folder".to_owned()
        } else {
            format!("`{}`", folder.display())
        };
        format!("{place} holds {}{more}", others.join(", "))
    };
    Some(Diagnostic::new(command, "cli-input-read", message, fix).with_subject(name.as_ref()))
}

/// Whether a file with this name may hold a problem to solve.
fn is_input_name(file: &Path) -> bool {
    let extension = file.extension().and_then(OsStr::to_str);
    matches!(
        extension,
        Some("txt" | "fsim" | "json" | "fs" | "inp" | "bdf" | "nas")
    )
}

/// Check an assembly and its named cards without opening a ledger or starting the solver.
fn validate_assembly(file: &Path, text: &str, mode: OutputMode) -> CommandOutput {
    let name = file.to_string_lossy();
    let mut opened = Opened::default();
    let mut bytes = Vec::new();
    for card in opened.assembly_cards(file, text) {
        match crate::read_card_pack(card.kind, &card.path, mode) {
            Ok(pack) => bytes.push(pack),
            Err(out) => return out,
        }
    }
    let packs: Vec<_> = bytes.iter().map(Vec::as_slice).collect();
    let admitted = fs_fsim::PackCatalog::from_raw_bytes(&packs)
        .and_then(|catalog| fs_fsim::admit_assembly_source(text.as_bytes(), &catalog));
    let out = match admitted {
        Err(error) => {
            let why = Diagnostic::new("validate", error.code, error.what, error.fix);
            refusal(
                mode,
                exit::REFUSED,
                &why.with_subject(name.as_ref()),
                Some(("validate", "refused", &name, None, 1)),
            )
        }
        Ok(_) => {
            let mut stdout = crate::format_result(mode, "validate", "ok", &name, None, 0);
            for (key, value) in [
                ("authority", "structural-assembly-admission"),
                ("no_claim", "nothing was computed or saved"),
            ] {
                match mode {
                    OutputMode::Text => {
                        let _ = writeln!(stdout, "{key}={value}");
                    }
                    OutputMode::Json => inject_json_field(&mut stdout, key, &quote(value)),
                }
            }
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            }
        }
    };
    opened.annotate(out, mode)
}

/// `frankensim validate` for a file that is no project: an assembly or kitchen is checked, and any other kind is named with the
/// command that checks and solves it. `None` for a project, and for a file that only the project reader can judge.
pub(crate) fn validate(file: &Path, mode: OutputMode) -> Option<CommandOutput> {
    if is_input_name(file)
        && let Some(diagnostic) = not_there("validate", file)
    {
        let name = file.to_string_lossy();
        let shown = Some(("validate", "refused", name.as_ref(), None, 0));
        return Some(refusal(mode, exit::INPUT, &diagnostic, shown));
    }
    if let Some(out) = crate::short_form::validate(file, mode) {
        return Some(out);
    }
    let kind = recognise(file).ok()??;
    if kind.name == "fsim-project" {
        return None;
    }
    if kind.name == KITCHEN_RUN_REQUEST_SCHEMA {
        return Some(crate::kitchen_file::validate(file, mode));
    }
    if kind.name == crate::layers_command::SCHEMA {
        return Some(crate::layers_command::validate(file, mode));
    }
    if kind.name == "assembly" {
        return Some(validate_assembly(file, &look(file)?, mode));
    }
    let name = file.to_string_lossy();
    let fix = match kind.takes {
        Takes::More(command) => format!("run `frankensim {}`", command.replace("FILE", &name)),
        Takes::Data(fix) => fix.to_owned(),
        _ => format!("`frankensim run {name}` checks it and solves it"),
    };
    let diagnostic = Diagnostic::new(
        "validate",
        "cli-validate-file-kind",
        format!(
            "`{name}` holds {}; `validate` checks cooling projects, assemblies and kitchens",
            kind.what
        ),
        fix,
    );
    Some(refusal(
        mode,
        exit::REFUSED,
        &diagnostic.with_subject(name.as_ref()),
        Some(("validate", "refused", &name, None, 0)),
    ))
}

const RESPONSES: Kind = kind(
    "responses.csv",
    "measured frequency responses",
    &["modes"],
    Takes::LedgerFlag,
);
const POINTS: Kind = kind(
    "points.csv",
    "paired design and measured positions",
    &["as-built"],
    Takes::LedgerFlag,
);
const PART: Kind = kind("part.step", "a CAD part", &["part"], Takes::Alone);
const STATIC_DECK: Kind = kind(
    "static.inp",
    "a finite-element deck",
    &["static-deck"],
    Takes::LedgerFlag,
);
const FREQUENCY_DECK: Kind = kind(
    "frequency.inp",
    "a finite-element deck that asks for natural frequencies",
    &["frequency-deck"],
    Takes::LedgerFlag,
);
const HEAT_DECK: Kind = kind(
    "heat.inp",
    "a finite-element deck that asks for temperatures",
    &["heat-deck"],
    Takes::LedgerFlag,
);
const EXPECTED_MODES: Kind = kind(
    "expected.csv",
    "a comparison table of expected modes",
    &[],
    Takes::Data(
        "supply the measured responses first, as in `frankensim modes <responses.csv> <expected.csv>`",
    ),
);

fn is_csv(file: &Path) -> bool {
    ends_in(file, "csv")
}

fn ends_in(file: &Path, extension: &str) -> bool {
    file.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(OsStr::new(extension)))
}

/// Whether a file is an Abaqus, CalculiX or Nastran input deck. `.dat` is Nastran's name for one, and that of the
/// results Abaqus and CalculiX print, so such a file must hold bulk data.
fn is_deck(file: &Path) -> bool {
    ["inp", "bdf", "nas", "blk", "bulk"]
        .iter()
        .any(|extension| ends_in(file, extension))
        || (ends_in(file, "dat")
            && look(file).is_some_and(|text| {
                text.lines().any(|line| {
                    let mut words = line.split_whitespace();
                    words
                        .next()
                        .is_some_and(|word| word.eq_ignore_ascii_case("BEGIN"))
                        && words
                            .next()
                            .is_some_and(|word| word.eq_ignore_ascii_case("BULK"))
                })
            }))
}

/// Recognise only the header. The owning command checks units, pairs and data rows.
fn measurement_table(text: &str) -> Option<&'static Kind> {
    let header = text
        .trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))?;
    let fields = header.split(',').map(str::trim);
    if fields.clone().next() == Some("frequency_hz") {
        return Some(
            if fields
                .clone()
                .any(|name| name.ends_with("_re") || name.ends_with("_im"))
            {
                &RESPONSES
            } else {
                &EXPECTED_MODES
            },
        );
    }
    if fields.clone().any(|name| name == "point")
        && fields
            .clone()
            .any(|name| name == "measured_x" || name.starts_with("measured_x_"))
    {
        return Some(&POINTS);
    }
    None
}

/// The kind of a file, or `None` when `run` should read it and say itself what is wrong with it.
///
/// # Errors
/// JSON that does not parse, or that no command reads.
fn recognise(file: &Path) -> Result<Option<&'static Kind>, Diagnostic> {
    if frankenscript::is_program(file) {
        return Ok(None);
    }
    // An STL file may hold no text at all, and a STEP file may be longer than the look allows.
    if ["stl", "step", "stp"]
        .iter()
        .any(|kind| ends_in(file, kind))
    {
        return Ok(Some(&PART));
    }
    if is_deck(file) {
        return Ok(Some(match Procedure::of(file) {
            Procedure::Static => &STATIC_DECK,
            Procedure::Frequency => &FREQUENCY_DECK,
            Procedure::Heat => &HEAT_DECK,
        }));
    }
    let Some(text) = look(file) else {
        return Ok(None);
    };
    let by_name = |name: &str| KINDS.iter().find(|kind| kind.name == name);
    if is_csv(file)
        && let Some(kind) = measurement_table(&text)
    {
        return Ok(Some(kind));
    }
    if !text.trim_start().starts_with(['{', '[']) {
        let Some(head) = fs_ir::sexpr::first_list_atom(&text) else {
            return Ok(None);
        };
        // A cooling scene or a kitchen written as `.fsim` is an assembly that names its JSON schema.
        let lowered = KINDS.iter().find(|kind| {
            head == "assembly"
                && matches!(kind.takes, Takes::LedgerFlag | Takes::Folder)
                && text.contains(&format!(":schema \"{}\"", kind.name))
        });
        return Ok(lowered.or_else(|| by_name(head)));
    }
    let value = JsonValue::parse(&text);
    let schema = value.as_ref().ok().and_then(|value| {
        value
            .str_field("schema")
            .or_else(|| value.str_field("schema_id"))
    });
    if let Some(kind) = schema.and_then(by_name) {
        return Ok(Some(kind));
    }
    // Appliances in a room, without the request around them: `kitchen-run` completes it (`crate::kitchen_file`).
    if let Ok(value) = &value
        && schema.is_none()
        && value.get("assembly_id").is_some()
        && value.get("fixtures").is_some()
    {
        return Ok(by_name(KITCHEN_RUN_REQUEST_SCHEMA));
    }
    // Projects, assemblies and studies also have a JSON spelling, which carries the first clause and no schema.
    if let Some(head) = fs_ir::json::parse(&text)
        .ok()
        .as_ref()
        .and_then(|tree| tree.head())
    {
        return Ok(by_name(head));
    }
    match &value {
        Ok(value) => Err(unknown(file, value, schema)),
        Err(error) => Err(refuse(
            file,
            error.to_string(),
            "correct the JSON at that byte",
        )),
    }
}

/// The file's text, or `None` when it cannot be read as one bounded UTF-8 file.
fn look(file: &Path) -> Option<String> {
    let meta = std::fs::metadata(file).ok()?;
    if !meta.is_file() || meta.len() > MAX_LOOK_BYTES {
        return None;
    }
    let mut text = String::new();
    std::fs::File::open(file)
        .ok()?
        .take(MAX_LOOK_BYTES)
        .read_to_string(&mut text)
        .ok()?;
    Some(text)
}

/// A JSON file that names no known schema: say what it looks most like and what it lacks.
fn unknown(file: &Path, value: &JsonValue, schema: Option<&str>) -> Diagnostic {
    let has = |field: &&str| value.get(field).is_some();
    let same_but_version = schema.and_then(|schema| {
        KINDS
            .iter()
            .find(|kind| without_version(kind.name) == without_version(schema))
    });
    if let (Some(kind), Some(schema)) = (same_but_version, schema) {
        return refuse(
            file,
            format!(
                "its schema is `{schema}`, and this program reads `{}`",
                kind.name
            ),
            "use a file or a program of the matching version",
        );
    }
    let nearest = KINDS
        .iter()
        .map(|kind| (kind.fields.iter().filter(|field| has(field)).count(), kind))
        .filter(|(found, kind)| *found > 0 && 2 * found >= kind.fields.len())
        .max_by_key(|(found, _)| *found);
    let says = schema.map_or_else(
        || "it names no `schema`".to_owned(),
        |schema| format!("no command reads its schema `{schema}`"),
    );
    let Some((_, kind)) = nearest else {
        return refuse(
            file,
            says,
            "`run` opens assemblies, projects, studies and programs, device and electrothermal scenes, cooling scenes \
             and networks, alternating-current networks, kitchens, CAD parts and finite-element decks",
        );
    };
    let missing: Vec<String> = std::iter::once(format!("`\"schema\": \"{}\"`", kind.name))
        .chain(
            kind.fields
                .iter()
                .filter(|field| !has(field))
                .map(|field| format!("`{field}`")),
        )
        .collect();
    refuse(
        file,
        format!("{says}; it looks most like {}", kind.what),
        format!("for {}, add {}", kind.what, missing.join(", ")),
    )
}

/// `frankensim.system.v1` and `frankensim-kitchen-run-v1` without the version.
fn without_version(schema: &str) -> &str {
    schema
        .rsplit_once('v')
        .filter(|(_, number)| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|(name, _)| name.strip_suffix(['.', '-']))
        .unwrap_or(schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .unwrap()
    }

    fn words(line: &str) -> Vec<OsString> {
        line.split_whitespace().map(OsString::from).collect()
    }

    fn opened(line: &str) -> String {
        let opened = open(words(line)).unwrap_or_else(|d| panic!("{line}: {}", d.message));
        let args: Vec<_> = opened
            .args
            .iter()
            .map(|word| word.to_string_lossy().into_owned())
            .collect();
        args.join(" ")
    }

    /// A file with this content in a folder of its own.
    fn file(name: &str, content: &str) -> String {
        let folder = std::env::temp_dir().join(format!(
            "frankensim-open-file-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join(name);
        std::fs::write(&path, content).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn a_file_goes_to_the_command_that_owns_it() {
        let network = file("net.json", r#"{"schema":"frankensim.cooling-network.v1"}"#);
        assert_eq!(
            opened(&format!("run {network} my.db")),
            format!("cooling-network {network} --ledger my.db")
        );
        assert_eq!(
            opened(&format!("--json run {network}")),
            format!("--json cooling-network {network} --ledger frankensim.db")
        );
        assert_eq!(
            opened(&format!("run {network} --ledger own.db")),
            format!("cooling-network {network} --ledger own.db")
        );
        let study = file("study.fsim", "; a comment\n(fsim-study \"x\")");
        assert_eq!(
            opened(&format!("run {study} my.db --budget 3")),
            format!("study {study} my.db --budget 3")
        );
        let assembly = file("block.fsim", "(assembly \"block\")");
        assert_eq!(
            opened(&format!("run {assembly} --analysis modal")),
            format!("run {assembly} frankensim.db --analysis modal")
        );
        // A part with one steady conductance has no transient, so nobody has to ask for the steady solution.
        for (physics, fidelity, added) in [
            ("thermal", "(one-d-field 1)", " --analysis stationary"),
            (
                "thermal",
                "(ladder lumped (one-d-field 1))",
                " --analysis stationary",
            ),
            ("thermal", "(one-d-field 16)", ""),
            ("thermal mechanics", "(one-d-field 1)", ""),
            ("thermal", "lumped", ""),
        ] {
            let steady = file(
                "steady.fsim",
                &format!("(assembly \"s\" (part \"p\" :physics ({physics}) :fidelity {fidelity}))"),
            );
            assert_eq!(
                opened(&format!("run {steady} my.db")),
                format!("run {steady} my.db{added}"),
                "{physics} {fidelity}"
            );
            assert_eq!(
                opened(&format!("run {steady} my.db --analysis modal")),
                format!("run {steady} my.db --analysis modal")
            );
        }
        let scene = file(
            "scene.fsim",
            "(assembly \"s\" (provenance :schema \"frankensim.cooling-cht.v1\"))",
        );
        assert_eq!(
            opened(&format!("run {scene} my.db")),
            format!("cooling-cht {scene} --ledger my.db")
        );
        let kitchen = file(
            "diner.request.json",
            r#"{"schema":"frankensim.kitchen_run_request.v1"}"#,
        );
        assert_eq!(
            opened(&format!("run {kitchen} my.db")),
            format!("kitchen-run {kitchen} diner-results --ledger my.db")
        );
        let fryer = file("fryer.fsim.json", r#"{"assembly_id":"f","fixtures":[]}"#);
        assert_eq!(
            opened(&format!("run {fryer} my.db")),
            format!("kitchen-run {fryer} fryer-results --ledger my.db")
        );
        let bearing = file(
            "bearing.json",
            r#"{"schema":"frankensim.machine-bearing-spec.v1"}"#,
        );
        assert_eq!(
            opened(&format!("run {bearing} --radial-n 10")),
            format!("machine-bearing {bearing} --radial-n 10")
        );
    }

    #[test]
    fn other_command_lines_are_not_touched() {
        for line in [
            "solve project.fsim my.db",
            "run --resume",
            "run",
            "system scene.json --until 1",
            "--json --json run --resume abc",
            "explain",
        ] {
            assert_eq!(opened(line), line);
        }
        // A program, and a file that only the project reader can judge.
        let program = file("program.fs", "");
        let unknown = file("notes.fsim", "nothing to solve");
        for line in [
            format!("run {program} my.db --steps 2"),
            format!("run {unknown} my.db --materials a.fsmcdpk"),
        ] {
            assert_eq!(opened(&line), line);
        }
    }

    #[test]
    fn a_project_is_imported_once_from_the_files_it_pins() {
        let project = root().join("examples/heatsink-fan/heatsink-fan.fsim");
        let (project, folder) = (project.display(), project.parent().unwrap().display());
        let line = format!("run {project} no-such-ledger.db");
        let opened = open(words(&line)).unwrap();
        let import = opened.first.clone().unwrap().join(OsStr::new(" "));
        assert_eq!(
            import.to_string_lossy(),
            format!(
                "import {project} {folder}/heatsink.stl no-such-ledger.db --unit m --max-hole-edges 0"
            )
        );
        assert_eq!(opened.args.len(), 5, "{:?}", opened.args);
        assert_eq!(opened.args[3], "--materials");
        // A STEP file needs settings that the project does not state.
        let step = open(words(&format!("run {folder}/heatsink-fan-step.fsim x.db"))).unwrap();
        assert_eq!(step.first, None);
        assert!(
            step.lines.iter().any(|line| line.contains("--step-root")),
            "{:?}",
            step.lines
        );
        // Cards on the command line are the ones that are used.
        let given = open(words(&format!("{line} --materials mine.fsmcdpk"))).unwrap();
        assert_eq!(given.args.len(), 5, "{:?}", given.args);
        assert_eq!(given.args[4], "mine.fsmcdpk");
    }

    #[test]
    fn a_file_that_cannot_run_alone_says_what_it_is_and_what_it_lacks() {
        for (name, content, says) in [
            (
                "uq.json",
                r#"{"schema":"frankensim.cooling-network-uq.v1"}"#,
                "cooling-network-uq <network.json> ",
            ),
            (
                "bare.json",
                r#"{"elements":{},"connections":[],"duration_s":1}"#,
                "device scene",
            ),
            (
                "bare2.json",
                r#"{"elements":{},"connections":[],"duration_s":1}"#,
                "`step_s`",
            ),
            (
                "later.json",
                r#"{"schema":"frankensim.system.v9"}"#,
                "`frankensim.system.v1`",
            ),
            (
                "letter.json",
                r#"{"dear":"reader"}"#,
                "it names no `schema`",
            ),
            ("broken.json", r#"{"schema": }"#, "invalid JSON at byte 11"),
        ] {
            let path = file(name, content);
            let d = open(words(&format!("run {path} my.db"))).expect_err(name);
            assert_eq!(d.code, "cli-run-file-kind");
            let said = format!("{} / {}", d.message, d.fix);
            assert!(said.contains(says), "{name}: {said}");
        }
    }

    #[test]
    fn a_name_that_is_no_file_gets_the_names_that_are() {
        let there = file("my-heatsink.txt", "heatsink");
        let folder = Path::new(&there).parent().unwrap().to_path_buf();
        for other in [
            "a.json",
            "b.fsim",
            "my-slab.txt",
            "c.fs",
            "d.json",
            "photo.png",
        ] {
            std::fs::write(folder.join(other), "").unwrap();
        }
        let missing = folder.join("My-heatsnik.txt");
        let d = open(vec!["run".into(), missing.clone().into()]).expect_err("no such file");
        assert_eq!(d.code, "cli-input-read");
        assert_eq!(
            d.message,
            format!("there is no file `{}`", missing.display())
        );
        assert_eq!(
            d.fix,
            format!(
                "`{}` holds my-heatsink.txt, my-slab.txt, a.json, b.fsim, c.fs and 1 more",
                folder.display()
            )
        );
        let d = open(vec!["run".into(), folder.clone().into()]).expect_err("a folder");
        assert!(
            d.message.ends_with("is a folder, not a file"),
            "{}",
            d.message
        );
        let out = validate(&missing, OutputMode::Text).expect("validate says it too");
        assert_eq!(out.exit_code, exit::INPUT);
        assert!(out.stderr.contains("there is no file"), "{}", out.stderr);
        let nowhere = open(words("run no-such-folder/x.txt")).expect_err("no such folder");
        assert!(nowhere.fix.contains("frankensim new"), "{}", nowhere.fix);
    }

    /// A deck goes to the command its step asks for, in either dialect, also when the step stands in a file the deck
    /// includes. The numbers Abaqus and CalculiX print to a `.dat` file are no deck.
    #[test]
    fn run_sends_a_deck_to_the_command_of_its_step() {
        for (deck, verb) in [
            ("static-deck/cantilever.inp", "static-deck"),
            ("static-deck/cantilever.bdf", "static-deck"),
            ("frequency-deck/cantilever.inp", "frequency-deck"),
            ("frequency-deck/cantilever.bdf", "frequency-deck"),
            ("heat-deck/fin.inp", "heat-deck"),
        ] {
            let deck = root().join("examples").join(deck).display().to_string();
            assert_eq!(
                opened(&format!("run {deck} my.db --vtu=field.vtu")),
                format!("{verb} {deck} --ledger my.db --vtu=field.vtu")
            );
        }
        let top = file(
            "top.inp",
            "** *FREQUENCY in a comment\n*NODE\n1, 0., 0., 0.\n*Include, input=step.inp\n",
        );
        let step = Path::new(&top).with_file_name("step.inp");
        for (text, verb) in [
            ("*STEP\n* heat  transfer, steady state\n", "heat-deck"),
            ("*STEP\n*Frequency\n4\n", "frequency-deck"),
            ("*STEP\n*STATIC\n", "static-deck"),
            (
                "*STEP\n*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE\n",
                "static-deck",
            ),
        ] {
            std::fs::write(&step, text).unwrap();
            assert_eq!(
                opened(&format!("run {top}")),
                format!("{verb} {top} --ledger frankensim.db")
            );
        }
        let nastran = file("wing.dat", "sol 103\ncend\nbegin bulk\nenddata\n");
        assert_eq!(
            opened(&format!("run {nastran} w.db")),
            format!("frequency-deck {nastran} --ledger w.db")
        );
        let printed = file("job.dat", " E I G E N V A L U E   O U T P U T\n");
        assert!(recognise(Path::new(&printed)).unwrap().is_none());
        // A name typed wrong is answered with the decks that are there.
        let missing = Path::new(&top).with_file_name("tpo.inp");
        let d = open(vec!["run".into(), missing.into()]).expect_err("no such deck");
        assert!(d.fix.ends_with("holds top.inp, step.inp"), "{}", d.fix);
    }

    #[test]
    fn run_routes_the_wall_study_and_layered_board_to_their_solvers() {
        let examples = root().join("examples");
        let study = examples.join("system-study/study.json");
        let board = examples.join("electrothermal/circuit_board.json");
        let args = |path: &Path, options: &str| {
            let mut line = vec!["run".into(), path.as_os_str().to_owned()];
            line.extend(words(options));
            open(line).unwrap().args
        };
        assert_eq!(
            args(&study, "trial.db --budget 3"),
            [
                "study".into(),
                study.into_os_string(),
                "trial.db".into(),
                "--budget".into(),
                "3".into()
            ]
        );
        for tail in ["", " --budget 2"] {
            let resume = format!("--resume study-id trial.db{tail}");
            assert_eq!(
                open(words(&format!("--json run {resume}"))).unwrap().args,
                words(&format!("--json study {resume}"))
            );
        }
        for options in ["power.db", "--layers --ledger power.db"] {
            assert_eq!(
                args(&board, options),
                [
                    "electrothermal".into(),
                    board.as_os_str().to_owned(),
                    "--layers".into(),
                    "--ledger".into(),
                    "power.db".into()
                ]
            );
        }
    }

    #[test]
    fn run_opens_measurements_and_keeps_the_comparison_out_of_the_ledger_slot() {
        let examples = root().join("examples");
        let response = examples.join("modes/plate.csv").into_os_string();
        let theory = examples.join("modes/plate-theory.csv").into_os_string();
        let plate = examples.join("as-built/ball-plate.csv").into_os_string();
        let arguments = |mut files: Vec<OsString>, flags: &str| {
            files.insert(0, "run".into());
            files.extend(words(flags));
            open(files).unwrap().args
        };
        assert_eq!(
            arguments(vec![plate.clone()], "--tolerance 1um"),
            [
                "as-built".into(),
                plate,
                "--ledger".into(),
                DEFAULT_LEDGER.into(),
                "--tolerance".into(),
                "1um".into()
            ]
        );
        assert_eq!(
            arguments(vec![response.clone()], "m.db"),
            [
                "modes".into(),
                response.clone(),
                "--ledger".into(),
                "m.db".into()
            ]
        );
        assert_eq!(
            arguments(
                vec![response.clone(), theory.clone()],
                "--ledger m.db --from 300"
            ),
            [
                "modes".into(),
                response,
                theory.clone(),
                "--ledger".into(),
                "m.db".into(),
                "--from".into(),
                "300".into()
            ]
        );
        let error = open(vec!["run".into(), theory]).err().unwrap();
        assert!(error.fix.contains("frankensim modes"));
        assert_eq!(
            measurement_table("point,x,y,measured_x,measured_y")
                .unwrap()
                .name,
            POINTS.name
        );
        assert!(measurement_table("frequency,temperature\n0,20").is_none());
    }

    /// Every input file in the repository's example folders is a kind the table knows, so a new kind cannot ship
    /// without a command that opens it.
    #[test]
    fn every_shipped_example_is_a_known_kind() {
        let mut folders = vec![
            root().join("examples"),
            root().join("data/reference-project"),
            root().join("data/kitchens/appliances"),
            root().join("data/kitchens/wave2b/appliances"),
        ];
        let (mut solved, mut others) = (0, Vec::new());
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(&folder).unwrap() {
                let path = entry.unwrap().path();
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                // Tools keep their own state in hidden folders.
                if name.starts_with('.') {
                    continue;
                }
                if path.is_dir() {
                    folders.push(path);
                    continue;
                }
                if ![".json", ".fsim", ".inp", ".bdf"]
                    .iter()
                    .any(|ending| name.ends_with(ending))
                {
                    continue;
                }
                match recognise(&path) {
                    Ok(Some(kind)) if !matches!(kind.takes, Takes::Data(_)) => solved += 1,
                    // Records of finished runs, of sealed predictions and of how a file was made.
                    _ if name.contains("receipt")
                        || name.contains("summary")
                        || name.contains("provenance")
                        || name == "predictions.json" => {}
                    _ => others.push(path.strip_prefix(root()).unwrap().display().to_string()),
                }
            }
        }
        assert!(others.is_empty(), "no command opens: {others:#?}");
        assert!(solved > 300, "only {solved} example files were found");
    }
}
