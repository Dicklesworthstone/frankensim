//! A part described in a dozen lines, and the full file it stands for.
//!
//! The first word of a short file is its kind, one of [`KINDS`]. Every line after it is one word and what it says:
//!
//! ```text
//! heatsink
//!   material    aluminum 6061-T6
//!   base        80 x 60 x 5 mm
//!   fins        4, 6 mm thick, 20 mm high
//!   heat        3 W under the base
//!   air         20 C, fan 2 L/s
//!   keep        hottest point below 75 C
//! ```
//!
//! [`read`] turns it into the full file, the geometry and the cards that go with it, and a list of everything the file
//! left open: the value that was taken, where that value comes from, and how to say something else. Nothing is taken
//! silently, and nothing the file says is changed. [`write_beside`] puts the full files in a folder next to the short
//! one, and `frankensim run` then solves the full file as if it had been given that; [`report`] adds the faces, the
//! answer and the assumptions to its output. An assumption with a number is tried: the full file is solved again with
//! another value, and the difference in the answer is what the assumption is worth.

mod bracket;
mod heatsink;
mod kitchen;
mod layers;
pub(crate) use layers::display_layers;
pub(crate) use material::{cards_called, tokens, weighed, weighed_in_catalog};
mod material;
mod measure;
mod picture;
mod slab;

use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use crate::json_read::JsonValue;
use crate::{CommandOutput, Diagnostic, OutputMode, exit, inject_json_field, push_json_string};

/// The kinds of part, each with a file to start from.
const KINDS: &[(&str, &str)] = &[
    ("heatsink", include_str!("short_form/heatsink.txt")),
    ("slab", include_str!("short_form/slab.txt")),
    ("bracket", include_str!("short_form/bracket.txt")),
    ("kitchen", include_str!("short_form/kitchen.txt")),
    ("wall", include_str!("short_form/wall.txt")),
    ("pipe", include_str!("short_form/pipe.txt")),
];

/// The kind of ledger artifact that holds a short file as it was written.
const SHORT_FILE_KIND: &str = "short-file";
/// A file longer than this is not a short one.
const MAX_BYTES: u64 = 64 * 1024;

/// Why a short file cannot be read, in words, and what to write instead.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Refused {
    /// The line in the file, counted from 1.
    line: Option<usize>,
    what: String,
    fix: String,
}

impl Refused {
    /// The refusal as the output of a command.
    fn output(self, command: &'static str, file: &Path, mode: OutputMode) -> CommandOutput {
        crate::refusal(mode, exit::INPUT, &self.diagnostic(command, file), None)
    }

    fn new(line: Option<usize>, what: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            line,
            what: what.into(),
            fix: fix.into(),
        }
    }

    fn diagnostic(self, command: &'static str, file: &Path) -> Diagnostic {
        let name = file.display().to_string();
        let what = match self.line {
            Some(line) => format!("line {line} of `{name}`: {}", self.what),
            None => format!("`{name}`: {}", self.what),
        };
        Diagnostic::new(command, "cli-short-file", what, self.fix).with_subject(name)
    }
}

/// What the answer does when an assumption is wrong.
#[derive(Debug, Clone, PartialEq)]
enum Effect {
    /// Known without a solve.
    Said(String),
    /// Carried by one row of the run's own uncertainty budget.
    Budget(&'static str),
    /// The same row for a card that states no error: what the short form takes it to be worth, in the answer's SI unit.
    Taken(&'static str, f64),
    /// Left out, and could only cool the part, by at most about this much [K].
    Cooler(f64),
    /// Other values, each with the full file that has it, or why there is none.
    Try(Vec<(String, Result<String, String>)>),
}

/// Something the short file does not say.
#[derive(Debug, Clone, PartialEq)]
struct Assumed {
    what: &'static str,
    /// What was taken, where it comes from.
    value: String,
    source: String,
    /// The line that says something else.
    write: &'static str,
    effect: Effect,
}

/// One face of the part, or a group of faces treated alike.
#[derive(Debug, Clone, PartialEq)]
struct Face {
    name: String,
    area_m2: f64,
    /// What happens there.
    says: String,
}

/// What the answer of a design study means for the plate it stands for.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Bend {
    /// Mean displacement under the load [m] for each joule per metre of the study's compliance.
    per_joule: f64,
    /// How far it may bend [m].
    limit: f64,
    /// How much further it may bend than that for what the card says about its modulus and about its Poisson ratio, as
    /// shares. None where the card does not say it.
    further: (Option<f64>, Option<f64>),
}

/// What lies between a source and the metal it sits on. The heat crosses it evenly, so the source is hotter than the
/// metal under it by the same step everywhere, and its hottest point sits above that of the metal.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Joint {
    /// That step [K].
    rise: f64,
    /// How far off it may be [K], if anybody says it.
    error: Option<f64>,
}

/// What the run of a heatsink does not know.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Beside {
    joint: Option<Joint>,
    /// What the spread of the surface's emissivity is worth [K], where the part radiates.
    surface: Option<f64>,
}

/// What solves the full file.
#[derive(Debug, Clone, Copy, PartialEq)]
enum By {
    /// A cooling project; its answer is the hottest temperature, of the source where there is a joint.
    Cooling(Beside),
    /// An assembly at rest; its answer is the heat that passes a slab of this thickness and smaller side [m].
    Assembly { thick: f64, width: f64 },
    /// A study of a stiff shape; its answer is how far the load moves.
    Study(Bend),
    /// A kitchen's monthly limit [$] and the basis for its appliance power shares.
    Kitchen { limit: f64, shares: &'static str },
    /// The layers of a wall or a pipe; its answer is the heat that passes, or the temperature of one side.
    Layers,
}

/// The full form of a short file.
#[derive(Debug, Clone, PartialEq)]
struct Expanded {
    kind: &'static str,
    by: By,
    /// File names and contents. The first one is the full file.
    files: Vec<(String, Vec<u8>)>,
    faces: Vec<Face>,
    assumed: Vec<Assumed>,
    /// The full file in the form the assumptions are tried on, when there is something to try.
    quick: Option<String>,
    /// The full file whose answer the true one cannot exceed, when there is such a file.
    most: Option<String>,
}

impl Expanded {
    /// How many more solves the assumptions take, the one they are compared with included.
    fn tries(&self) -> usize {
        let others: usize = self
            .assumed
            .iter()
            .map(|assumed| match &assumed.effect {
                Effect::Try(others) => others.iter().filter(|(_, text)| text.is_ok()).count(),
                _ => 0,
            })
            .sum();
        others + usize::from(others > 0 && self.quick.is_some())
    }
}

/// One line of a short file: its first word, and the rest.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Line {
    number: usize,
    key: String,
    rest: String,
}

impl Line {
    fn refused(&self, what: impl Into<String>, fix: impl Into<String>) -> Refused {
        Refused::new(Some(self.number), what, fix)
    }
}

/// Whether `typed` is `meant` with one letter too many, one missing, one wrong, or two neighbours swapped.
fn one_slip(typed: &str, meant: &str) -> bool {
    let (typed, meant): (Vec<char>, Vec<char>) = (typed.chars().collect(), meant.chars().collect());
    let same = typed.iter().zip(&meant).take_while(|(a, b)| a == b).count();
    match (&typed[same..], &meant[same..]) {
        ([_, typed @ ..], [_, meant @ ..]) if typed == meant => true,
        ([a, b, typed @ ..], [c, d, meant @ ..]) if a == d && b == c && typed == meant => true,
        ([_, typed @ ..], meant) if typed == meant => true,
        (typed, [_, meant @ ..]) => typed == meant,
        _ => false,
    }
}

/// The lines of a short file, taken out one by one so that none is overlooked.
struct Lines {
    kind: &'static str,
    left: Vec<Line>,
}

impl Lines {
    /// The line that starts with `key`.
    fn take(&mut self, key: &str) -> Result<Option<Line>, Refused> {
        let mut found: Option<Line> = None;
        while let Some(at) = self.left.iter().position(|line| line.key == key) {
            let line = self.left.remove(at);
            if let Some(first) = found {
                return Err(line.refused(
                    format!("`{key}` is given twice, first on line {}", first.number),
                    "keep one of the two lines",
                ));
            }
            found = Some(line);
        }
        Ok(found)
    }

    /// The line that starts with `key`, which the file cannot do without.
    fn need(&mut self, key: &str, says: &str, example: &str) -> Result<Line, Refused> {
        self.take(key)?.ok_or_else(|| {
            if let Some(line) = self.left.iter().find(|line| one_slip(&line.key, key)) {
                return line.refused(
                    format!("a {} has no `{}`; `{key}` says {says}", self.kind, line.key),
                    format!("write `{key} {}`", line.rest),
                );
            }
            Refused::new(
                None,
                format!("the {} does not say {says}", self.kind),
                format!("add a line such as `{key} {example}`"),
            )
        })
    }

    /// Every line that starts with `key`, of which the file cannot do without the first.
    fn needs(&mut self, key: &str, says: &str, example: &str) -> Result<Vec<Line>, Refused> {
        let mut found = Vec::new();
        while let Some(at) = self.left.iter().position(|line| line.key == key) {
            found.push(self.left.remove(at));
        }
        if found.is_empty() {
            found.push(self.need(key, says, example)?);
        }
        Ok(found)
    }

    /// Refuse a line that nobody took.
    fn end(&self, takes: &str) -> Result<(), Refused> {
        match self.left.first() {
            None => Ok(()),
            Some(line) => Err(line.refused(
                format!("a {} has no `{}`", self.kind, line.key),
                format!("it takes {takes}; `#` starts a remark"),
            )),
        }
    }
}

/// The kind a text starts with, or `None` for any other file.
fn kind_of(text: &str) -> Option<&'static str> {
    let first = text
        .lines()
        .map(|line| line.split('#').next().unwrap_or("").trim())
        .find(|line| !line.is_empty())?;
    // Words after the kind are for [`read`] to refuse.
    let first = first
        .split(|c: char| c.is_whitespace() || c == ':')
        .next()?;
    KINDS
        .iter()
        .map(|(kind, _)| *kind)
        .find(|kind| first.eq_ignore_ascii_case(kind))
}

/// Recognise a short file without ever solving just its first 64 KiB.
fn short_text(file: &Path) -> Option<Result<String, Refused>> {
    let mut bytes = Vec::new();
    let handle = std::fs::File::open(file).ok()?;
    handle.take(MAX_BYTES + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAX_BYTES {
        // The extra byte may start a multibyte character. Only the kind is
        // needed to refuse this file. Other formats keep their own limits.
        kind_of(&String::from_utf8_lossy(&bytes))?;
        return Some(Err(Refused::new(
            None,
            "the short file exceeds 64 KiB",
            "shorten the comments or use the full format",
        )));
    }
    let text = String::from_utf8(bytes).ok()?;
    kind_of(&text).map(|_| Ok(text))
}

/// A short file on its way through `run`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Short {
    file: PathBuf,
    text: String,
    full: Expanded,
}

/// If `args` is `run <short file> ...`, write its full files and put the full file in its place. Any other command line
/// comes back unchanged.
///
/// # Errors
/// The finished output: a refusal, or the full file for `--show-full`.
pub(crate) fn open(
    mut args: Vec<OsString>,
    mode: OutputMode,
) -> Result<(Vec<OsString>, Option<Short>), CommandOutput> {
    let words: Vec<usize> = (0..args.len()).filter(|at| args[*at] != "--json").collect();
    let (Some(&verb), Some(&at)) = (words.first(), words.get(1)) else {
        return Ok((args, None));
    };
    if args[verb] != "run" {
        return Ok((args, None));
    }
    let file = PathBuf::from(&args[at]);
    let Some(text) = short_text(&file) else {
        return Ok((args, None));
    };
    let text = text.map_err(|why| why.output("run", &file, mode))?;
    let full = read(&file, &text).map_err(|why| why.output("run", &file, mode))?;
    if args.iter().any(|word| word == "--show-full") {
        return Err(show_full(&full, mode));
    }
    args[at] = write_beside(&file, &full)
        .map_err(|why| why.output("run", &file, mode))?
        .into();
    if matches!(full.by, By::Assembly { .. }) && args.iter().all(|word| word != "--analysis") {
        args.extend(["--analysis".into(), "stationary".into()]);
    }
    if mode == OutputMode::Text && matches!(full.by, By::Cooling(_) | By::Study(_)) {
        eprintln!(
            "note: solving; this can take minutes, and nothing more is printed until there is an answer"
        );
    }
    Ok((args, Some(Short { file, text, full })))
}

/// `frankensim validate <short file>`, or `None` for any other file.
pub(crate) fn validate(file: &Path, mode: OutputMode) -> Option<CommandOutput> {
    let text = short_text(file)?;
    Some(match text.and_then(|source| read(file, &source)) {
        Ok(full) => checked(file, &full, mode),
        Err(why) => why.output("validate", file, mode),
    })
}

impl Short {
    /// Keep the short file in the ledger of its finished run, and add the faces, the assumptions and the answer in
    /// words to the output.
    pub(crate) fn finish(
        &self,
        out: CommandOutput,
        ledger_path: &Path,
        cards: &[(crate::CardPackKind, PathBuf)],
        mode: OutputMode,
    ) -> CommandOutput {
        let finished = match self.full.by {
            // A kitchen's report is a file, and it is what the run left.
            By::Kitchen { .. } => written_to(&out.stdout, mode),
            By::Layers => ledger_run(&out, mode),
            _ => crate::extract_run_id_from_output(&out.stdout, mode),
        };
        let Some(run) = finished.filter(|_| out.exit_code == exit::SUCCESS) else {
            return self.unfinished(out);
        };
        let opened = crate::open_solve_ledger(ledger_path, &run, mode)
            .and_then(|ledger| Ok((ledger, crate::admit_card_packs(cards, mode)?)));
        let (ledger, cards) = match opened {
            Ok(opened) => opened,
            Err(refused) => {
                return CommandOutput {
                    stdout: out.stdout + &refused.stdout,
                    ..refused
                };
            }
        };
        let mut out = out;
        if let Err(error) = ledger.put_artifact(SHORT_FILE_KIND, self.text.as_bytes(), None) {
            let _ = writeln!(
                out.stderr,
                "note: the ledger did not take the short file: {error}"
            );
        }
        let printed = (self.full.by == By::Layers).then(|| out.stdout.clone());
        let report_of = |run: &str| {
            match self.full.by {
                By::Cooling(_) => {
                    crate::what_would_change::report_of(&ledger, run).map_err(|why| why.what)?
                }
                By::Assembly { .. } => heat_budget(&ledger, run)?,
                By::Study(_) => study_receipt(&ledger, run)?,
                By::Kitchen { .. } => std::fs::read_to_string(run)
                    .ok()
                    .and_then(|text| JsonValue::parse(&text).ok()),
                // The command prints its whole result.
                By::Layers => printed
                    .as_deref()
                    .and_then(|text| JsonValue::parse(text).ok()),
            }
            .ok_or_else(|| "its report cannot be read".to_owned())
        };
        let base = match report_of(&run) {
            Ok(base) => base,
            Err(why) => {
                let _ = writeln!(out.stderr, "note: run {run} finished, but {why}");
                return out;
            }
        };
        if self.full.by == By::Layers && mode == OutputMode::Text {
            // Lines for a reader in the place of the result; the page of the run has the rest.
            out.stdout = layers::shown(&base, &run);
            out.stderr = out
                .stderr
                .lines()
                .filter(|line| !line.starts_with("ledger_") && !line.starts_with("artifact_graph_"))
                .flat_map(|line| [line, "\n"])
                .collect();
        }
        let tries = self.full.tries();
        let kitchen = matches!(self.full.by, By::Kitchen { .. });
        if tries > 0 && !kitchen && mode == OutputMode::Text {
            let answer = Answer::read(&base, self.full.by);
            eprintln!(
                "{}Solving {tries} more times, to see what the assumptions are worth.",
                answer.map_or_else(String::new, |answer| in_words(&answer, &self.full.assumed)
                    + "\n")
            );
        }
        let mut solve = |text: &str| {
            if kitchen {
                return kitchen_report(text);
            }
            crate::what_would_change::solve_text(&ledger, &cards, &run, text)
                .and_then(|run| report_of(&run))
        };
        let mut out = report(&self.file, &self.full, &base, &mut solve, out, mode);
        // A study has its `report` line already, and a kitchen's report is a file that holds every row.
        if kitchen && mode == OutputMode::Text {
            let _ = writeln!(out.stdout, "  the figures behind it: {run}");
        }
        if let (OutputMode::Text, By::Cooling(_) | By::Assembly { .. } | By::Layers, Some(run)) = (
            mode,
            self.full.by,
            crate::extract_run_id_from_output(&out.stdout, mode),
        ) {
            let named = if ledger_path == Path::new(crate::open_file::DEFAULT_LEDGER) {
                String::new()
            } else {
                format!(" {}", ledger_path.display())
            };
            let _ = writeln!(
                out.stdout,
                "  the figures behind it: frankensim explain {run}{named}"
            );
        }
        out
    }

    /// The output of a run that gave no answer. A study that ran out of time says only that; add what to do.
    fn unfinished(&self, mut out: CommandOutput) -> CommandOutput {
        if out.exit_code == exit::BUDGET && matches!(self.full.by, By::Study(_)) {
            let full = folder(&self.file).join(&self.full.files[0].0);
            let _ = writeln!(
                out.stderr,
                "note: there is no answer, because the study was not finished in the time it has: run it again on a \
                 machine with less to do, or make :wall-time in `{}` longer and run that file",
                full.display()
            );
        }
        out
    }
}

/// Read a short file and write out what it stands for.
///
/// # Errors
/// The line that cannot be read or the one that is missing, with what to write.
fn read(file: &Path, text: &str) -> Result<Expanded, Refused> {
    let Some(kind) = kind_of(text) else {
        let names: Vec<&str> = KINDS.iter().map(|(kind, _)| *kind).collect();
        return Err(Refused::new(
            None,
            "it does not start with the kind of part it describes",
            format!("let the first line be one of: {}", names.join(", ")),
        ));
    };
    let mut left = Vec::new();
    for (at, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() || line.eq_ignore_ascii_case(kind) && left.is_empty() {
            continue;
        }
        let (key, rest) = line
            .split_once(|c: char| c.is_whitespace() || c == ':')
            .unwrap_or((line, ""));
        if left.is_empty() && key.eq_ignore_ascii_case(kind) {
            return Err(Refused::new(
                Some(at + 1),
                format!("the first line says more than what it is: `{line}`"),
                format!("write `{kind}` alone; a name for it goes behind a `#`"),
            ));
        }
        left.push(Line {
            number: at + 1,
            key: key.to_lowercase(),
            rest: rest.trim_start_matches([':', ' ', '\t']).trim().to_owned(),
        });
    }
    let lines = Lines { kind, left };
    match kind {
        "slab" => slab::expand(file, text, lines),
        "bracket" => bracket::expand(file, text, lines),
        "kitchen" => kitchen::expand(file, text, lines),
        "wall" | "pipe" => layers::expand(file, lines),
        _ => heatsink::expand(file, text, lines),
    }
}

/// The folder for the full files of `heatsink.txt`: `heatsink-full`, beside it.
fn folder(file: &Path) -> PathBuf {
    let stem = file.file_stem().unwrap_or_default().to_string_lossy();
    file.with_file_name(format!("{stem}-full"))
}

/// The checksums of what this program last wrote into the folder, one line for each file, as `b3sum -c` reads them.
const WRITTEN: &str = "written.b3";

/// Write the full files beside the short one and return the path of the full file. A folder that already holds these
/// bytes is left alone.
///
/// # Errors
/// A file that cannot be written, or one that somebody changed since it was written: then nothing is written at all.
fn write_beside(file: &Path, full: &Expanded) -> Result<PathBuf, Refused> {
    let folder = folder(file);
    let failed = |path: &Path, error: std::io::Error| {
        Refused::new(
            None,
            format!("cannot write `{}`: {error}", path.display()),
            "put the short file in a folder you may write to",
        )
    };
    std::fs::create_dir_all(&folder).map_err(|error| failed(&folder, error))?;
    let solved = folder.join(&full.files[0].0);
    let line =
        |name: &str, bytes: &[u8]| format!("{}  {name}\n", fs_blake3::hash_bytes(bytes).to_hex());
    let record = folder.join(WRITTEN);
    let written = std::fs::read_to_string(&record).unwrap_or_default();
    let mut wanted = Vec::new();
    for (name, bytes) in &full.files {
        let path = folder.join(name);
        match std::fs::read(&path) {
            Ok(old) if &old == bytes => {}
            Ok(old) if !written.contains(&line(name, &old)) => {
                return Err(Refused::new(
                    None,
                    format!(
                        "`{}` was changed since the program wrote it, and this run would write over it",
                        path.display()
                    ),
                    format!(
                        "solve the changed files with `frankensim run {}`, or move them elsewhere and run this file again",
                        solved.display()
                    ),
                ));
            }
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                return Err(failed(&path, error));
            }
            _ => wanted.push((path, bytes)),
        }
    }
    for (path, bytes) in wanted {
        std::fs::write(&path, bytes).map_err(|error| failed(&path, error))?;
    }
    let now: String = full.files.iter().map(|(n, b)| line(n, b)).collect();
    if now != written {
        std::fs::write(&record, now).map_err(|error| failed(&record, error))?;
    }
    Ok(solved)
}

/// `frankensim new <kind> <file>`: a commented file that runs as it is.
pub(crate) fn new_file(kind: &str, file: &Path, mode: OutputMode) -> CommandOutput {
    let refused = |code: &str, what: String, fix: String, class: u8| {
        let diagnostic = Diagnostic::new("new", code, what, fix);
        crate::refusal(mode, class, &diagnostic, None)
    };
    let Some((kind, text)) = KINDS.iter().find(|(name, _)| *name == kind) else {
        let names: Vec<&str> = KINDS.iter().map(|(name, _)| *name).collect();
        return refused(
            "cli-new-kind",
            format!("there is no example of a `{kind}`"),
            format!("ask for one of: {}", names.join(", ")),
            exit::USAGE,
        );
    };
    let written = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(file)
        .and_then(|mut out| std::io::Write::write_all(&mut out, text.as_bytes()));
    if let Err(error) = written {
        return refused(
            "cli-new-write",
            format!("cannot write `{}`: {error}", file.display()),
            "name a file that does not exist yet, in a folder you may write to".to_owned(),
            exit::INPUT,
        );
    }
    let next = format!("frankensim run {}", file.display());
    record(
        mode,
        "new",
        &[
            ("kind", (*kind).to_owned()),
            ("file", file.display().to_string()),
            ("next", next),
        ],
    )
}

/// A finished command that solved nothing: `key=value` lines, or one JSON object. A key given more than once is a list.
fn record(mode: OutputMode, command: &str, fields: &[(&str, String)]) -> CommandOutput {
    let mut stdout = String::new();
    match mode {
        OutputMode::Text => {
            let _ = writeln!(stdout, "status=ok\ncommand={command}");
            for (key, value) in fields {
                let _ = writeln!(stdout, "{key}={}", crate::cli_output::escape_text(value));
            }
        }
        OutputMode::Json => {
            stdout.push_str("{\"status\":\"ok\",\"command\":");
            push_json_string(&mut stdout, command);
            for (at, (key, value)) in fields.iter().enumerate() {
                if fields[..at].iter().any(|(earlier, _)| earlier == key) {
                    continue;
                }
                let _ = write!(stdout, ",\"{key}\":");
                let same: Vec<&String> = fields
                    .iter()
                    .filter(|(k, _)| k == key)
                    .map(|(_, v)| v)
                    .collect();
                if same.len() == 1 {
                    push_json_string(&mut stdout, value);
                    continue;
                }
                for (at, value) in same.into_iter().enumerate() {
                    stdout.push(if at == 0 { '[' } else { ',' });
                    push_json_string(&mut stdout, value);
                }
                stdout.push(']');
            }
            stdout.push_str("}\n");
        }
    }
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

/// `frankensim run <short file> --show-full`: the full file, and nothing is solved.
fn show_full(full: &Expanded, mode: OutputMode) -> CommandOutput {
    let text = String::from_utf8_lossy(&full.files[0].1).into_owned();
    let stdout = match mode {
        OutputMode::Text => format!("{text}\n"),
        OutputMode::Json => {
            let mut out = String::from("{\"full\":");
            push_json_string(&mut out, &text);
            out.push_str("}\n");
            out
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

/// `frankensim validate <short file>`: what it stands for, without solving it.
fn checked(file: &Path, full: &Expanded, mode: OutputMode) -> CommandOutput {
    let mut fields = vec![
        ("file", file.display().to_string()),
        ("kind", full.kind.to_owned()),
    ];
    for face in &full.faces {
        fields.push(("face", face_line(face)));
    }
    for assumed in &full.assumed {
        fields.push((
            "assumed",
            format!("{}: {} ({})", assumed.what, assumed.value, assumed.source),
        ));
    }
    let no_claim = match full.by {
        By::Study(_) => "the file can be read; nothing was solved",
        By::Kitchen { .. } => {
            "the file can be read and the appliances fit in the room; nothing was computed"
        }
        By::Cooling(_) | By::Assembly { .. } => {
            "the file can be read and names a card that covers its temperatures; nothing was solved"
        }
        By::Layers => {
            "the file can be read and every layer has a conductivity; `run` gives the answer"
        }
    };
    fields.push(("no_claim", no_claim.to_owned()));
    record(mode, "validate", &fields)
}

fn face_line(face: &Face) -> String {
    if face.area_m2 == 0.0 {
        return format!("{}: {}", face.name, face.says);
    }
    if face.area_m2 >= 1.0 {
        return format!("{} {:.2} m2, {}", face.name, face.area_m2, face.says);
    }
    format!("{} {:.2} cm2, {}", face.name, face.area_m2 * 1e4, face.says)
}

/// The requirements and error terms that a finished assembly run kept.
fn heat_budget(ledger: &fs_ledger::Ledger, run: &str) -> Result<Option<JsonValue>, String> {
    let id = crate::solve::SolveRunId::parse_hex(run).ok_or("its number cannot be read")?;
    let kept = crate::assembly_run::explain_assembly_run(ledger, id).map_err(|why| why.what)?;
    Ok(kept
        .qoi_budget_json
        .and_then(|text| JsonValue::parse(&text).ok()))
}

/// The report file that a finished `kitchen-run` names.
fn written_to(stdout: &str, mode: OutputMode) -> Option<String> {
    match mode {
        OutputMode::Json => JsonValue::parse(stdout)
            .ok()?
            .str_field("artifact_path")
            .map(str::to_owned),
        OutputMode::Text => stdout
            .lines()
            .find_map(|line| line.strip_prefix("artifact=").map(str::to_owned)),
    }
}

/// The run that a command with `--ledger` left there.
fn ledger_run(out: &CommandOutput, mode: OutputMode) -> Option<String> {
    match mode {
        OutputMode::Json => {
            let result = JsonValue::parse(&out.stdout).ok()?;
            let run = result.path(&["ledger", "run_id"])?.as_str()?;
            Some(run.to_owned())
        }
        OutputMode::Text => out
            .stderr
            .lines()
            .find_map(|line| line.strip_prefix("ledger_run_id=").map(str::to_owned)),
    }
}

/// The report on a kitchen with another value in it.
fn kitchen_report(text: &str) -> Result<JsonValue, String> {
    let report = crate::kitchen_run::screen_request(text)?;
    let report = fs_scenario::kitchen::write_canonical_json(&report)
        .map_err(|why| format!("its report cannot be written: {why:?}"))?;
    JsonValue::parse(&report).map_err(|_| "its report cannot be read".to_owned())
}

/// The ledger that a finished `kitchen-run` was told to use.
pub(crate) fn kitchen_ledger(args: &[OsString]) -> Option<PathBuf> {
    args.iter().enumerate().find_map(|(at, word)| {
        if word == "--ledger" {
            return args.get(at + 1).map(PathBuf::from);
        }
        word.to_str()?.strip_prefix("--ledger=").map(PathBuf::from)
    })
}

/// What a finished design study kept.
fn study_receipt(ledger: &fs_ledger::Ledger, run: &str) -> Result<Option<JsonValue>, String> {
    const MOST: u64 = 16 * 1024 * 1024;
    let read = |id: &str| {
        let id = fs_blake3::ContentHash::from_hex(id).ok_or("its number cannot be read")?;
        let kept = ledger
            .get_artifact_bounded(&id, MOST)
            .map_err(|why| why.to_string())?;
        Ok::<_, String>(
            kept.and_then(|bytes| String::from_utf8(bytes).ok())
                .and_then(|text| JsonValue::parse(&text).ok()),
        )
    };
    let receipt = read(run.strip_prefix("study-").unwrap_or(run))?;
    // Without a check on finer grids, the study's own report has the compliance of its last shape.
    let report = receipt
        .as_ref()
        .filter(|receipt| receipt.get("design_compliance").is_none())
        .and_then(|receipt| receipt.str_field("report_json"));
    match report {
        Some(report) => read(report),
        None => Ok(receipt),
    }
}

/// What the answer is a number of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    Kelvin,
    Watt,
    Metre,
    Dollar,
}

impl Unit {
    /// The answer or its limit, as people read it.
    fn value(self, si: f64) -> String {
        match self {
            Self::Kelvin => celsius(si),
            Self::Watt if si != 0.0 && si.abs() < 0.001 => {
                format!("{} W", crate::cli_output::figure(si))
            }
            Self::Watt => {
                let digits = match si.abs() {
                    100.0.. => 0,
                    10.0.. => 1,
                    1.0.. => 2,
                    _ => 3,
                };
                format!("{si:.digits$} W")
            }
            Self::Metre if si != 0.0 && si.abs() < 1e-6 => {
                format!("{} mm", crate::cli_output::figure(si * 1e3))
            }
            Self::Metre => {
                let mm = si * 1e3;
                let digits = match mm.abs() {
                    100.0.. => 0,
                    10.0.. => 1,
                    1.0.. => 2,
                    _ => 3,
                };
                format!("{mm:.digits$} mm")
            }
            Self::Dollar if si.abs() < 100.0 => format!("{si:.2} $"),
            Self::Dollar => format!("{si:.0} $"),
        }
    }

    /// A difference between two answers.
    fn difference(self, si: f64) -> String {
        match self {
            Self::Kelvin if si != 0.0 && si.abs() < 0.1 => {
                format!("{} C", crate::cli_output::figure(si))
            }
            Self::Kelvin => format!("{si:.1} C"),
            Self::Watt | Self::Metre | Self::Dollar => self.value(si),
        }
    }

    /// A small part of a difference.
    fn share(self, si: f64) -> String {
        match self {
            Self::Kelvin if si != 0.0 && si.abs() < 0.01 => self.difference(si),
            Self::Kelvin => format!("{si:.2} C"),
            Self::Watt | Self::Metre | Self::Dollar => self.value(si),
        }
    }
}

/// The answer of one finished run.
#[derive(Debug, Clone, PartialEq)]
struct Answer {
    unit: Unit,
    /// The value the first requirement is about, in SI units.
    value: f64,
    limit: f64,
    spare: f64,
    outcome: String,
    /// Uncertainty rows: kind and half-width, in SI units.
    terms: Vec<(String, Option<f64>)>,
    /// What no other shape of the same material can go below, in SI units.
    best: Option<f64>,
    /// The step across the joint, which `value` includes [K].
    joint: Option<f64>,
    /// What the true value cannot exceed, in SI units, as far as the file counts it.
    most: Option<f64>,
    /// Thickness and smaller side of the slab that the heat passes [m].
    slab: Option<[f64; 2]>,
    /// What the value is of, where the unit does not say it, and whether the limit is one from below.
    about: Option<(&'static str, bool)>,
}

/// The row of a kitchen whose file says how hard its appliances run.
const TOLD: &str = "shares-told";
const PARTLY_TOLD: &str = "shares-partly-told";

impl Answer {
    fn read(report: &JsonValue, by: By) -> Option<Self> {
        let rows = |key: &str| report.get(key).and_then(JsonValue::as_array).unwrap_or(&[]);
        if let By::Study(bend) = by {
            return Self::of_bend(report, bend);
        }
        if let By::Kitchen { limit, shares } = by {
            return Some(Self {
                unit: Unit::Dollar,
                value: report.path(&["bill", "month", "total_cost"])?.as_f64()?,
                limit,
                spare: 0.0,
                // How hard the appliances run is told or assumed, and never computed.
                outcome: "indeterminate".to_owned(),
                terms: vec![(shares.to_owned(), None)],
                best: None,
                joint: None,
                most: None,
                slab: None,
                about: None,
            });
        }
        let requirement = rows("requirements").first()?;
        if let By::Assembly { thick, width } = by {
            return Self::of_heat(requirement, [thick, width]);
        }
        let qoi = requirement.str_field("qoi")?;
        let value = rows("qois")
            .iter()
            .find(|row| row.str_field("name") == Some(qoi))?
            .f64_field("value")?;
        let metal = Self {
            unit: Unit::Kelvin,
            value,
            limit: requirement.f64_field("effective_limit")?,
            spare: requirement.f64_field("required_margin")?,
            outcome: requirement.str_field("outcome")?.to_owned(),
            terms: rows("budget_terms")
                .iter()
                .filter(|row| row.str_field("qoi") == Some(qoi))
                .filter_map(|row| Some((row.str_field("kind")?.to_owned(), row.f64_field("value"))))
                .collect(),
            best: None,
            joint: None,
            most: None,
            slab: None,
            about: None,
        };
        Some(match by {
            By::Cooling(beside) => metal.with(beside),
            By::Layers => {
                // One unstated conductivity leaves its group open. The known
                // effect of the other layers is still part of the error.
                let mut metal = metal;
                for row in rows("budget_terms") {
                    if row.f64_field("value").is_none()
                        && let (Some(kind), Some(part)) =
                            (row.str_field("kind"), row.f64_field("stated_part"))
                        && part > 0.0
                    {
                        metal.terms.push((kind.to_owned(), Some(part)));
                    }
                }
                let floor = requirement.str_field("relation") == Some("at-least");
                let (unit, what) = match qoi {
                    crate::layers_command::INNER => (Unit::Kelvin, "the inner side is"),
                    crate::layers_command::OUTER => (Unit::Kelvin, "the outer side is"),
                    _ => (Unit::Watt, "the heat that passes is"),
                };
                Self {
                    unit,
                    about: Some((what, floor)),
                    ..metal
                }
            }
            _ => metal,
        })
    }

    /// Add what the run did not know. A joint puts the source above the metal, which the run judged against the limit
    /// less that step. The errors of the joint and of the surface can take the verdict back.
    fn with(mut self, beside: Beside) -> Self {
        let mut open = false;
        if let Some(joint) = beside.joint {
            self.value += joint.rise;
            self.limit += joint.rise;
            self.joint = Some(joint.rise);
            self.terms.push(("joint".to_owned(), joint.error));
            open = joint.error.is_none();
        }
        if let Some(error) = beside.surface {
            self.terms.push(("surface".to_owned(), Some(error)));
        }
        if open || (beside != Beside::default() && self.left().abs() <= self.known()) {
            self.outcome = "indeterminate".to_owned();
        }
        self
    }

    /// The distance to the limit and what is to spare.
    fn left(&self) -> f64 {
        if self.floor() {
            return self.value - self.spare - self.limit;
        }
        self.limit - self.spare - self.value
    }

    /// Whether the value has to stay above the limit.
    fn floor(&self) -> bool {
        self.about.is_some_and(|(_, floor)| floor)
    }

    /// The errors that somebody measured or stated, added up.
    fn known(&self) -> f64 {
        self.terms.iter().filter_map(|(_, value)| *value).sum()
    }

    /// A trial fills in missing inputs for a whole group. The known budget already includes its stated part.
    fn additional(&self, kind: &str, trial: f64) -> f64 {
        let stated: f64 = self
            .terms
            .iter()
            .filter(|(name, _)| name == kind)
            .filter_map(|(_, n)| *n)
            .sum();
        (trial - stated).max(0.0)
    }

    /// The receipt of a design study: what the shape's compliance tends to on ever finer grids, or the finest value,
    /// or that of the one grid the study used.
    fn of_bend(receipt: &JsonValue, bend: Bend) -> Option<Self> {
        let read = |path: &[&str]| receipt.path(path).and_then(JsonValue::as_f64);
        let finest = || {
            let grids = receipt.path(&["design_compliance", "grids"])?.as_array()?;
            grids.last()?.f64_field("compliance_j")
        };
        let margin = read(&[
            "design_compliance",
            "error_terms",
            "discretization_cut_cells_and_quadrature_j",
        ]);
        let joules = read(&["design_compliance", "estimate_j"])
            .or_else(finest)
            .or_else(|| read(&["final_compliance_j"]))?;
        let metres = |joules: f64| joules * bend.per_joule;
        let margin = margin.map(metres);
        let mut terms = vec![("discretization".to_owned(), margin)];
        // The mesh and the card may both be off in the same direction.
        let most = metres(joules) + margin.unwrap_or(0.0);
        match bend.further {
            (Some(modulus), Some(poisson)) => {
                let both = (1.0 + modulus) * (1.0 + poisson) - 1.0;
                terms.push(("parameters".to_owned(), Some(most * both)));
            }
            (Some(modulus), None) => {
                terms.push(("parameters".to_owned(), Some(most * modulus)));
                terms.push(("poisson".to_owned(), None));
            }
            (None, _) => terms.push(("parameters".to_owned(), None)),
        }
        terms.push(("model-form".to_owned(), None));
        Some(Self {
            unit: Unit::Metre,
            value: metres(joules),
            limit: bend.limit,
            spare: 0.0,
            // The study judges no limit, and nobody measured the error of the model.
            outcome: "indeterminate".to_owned(),
            terms,
            best: read(&["compliance_limit", "lower_limit_j"]).map(metres),
            joint: None,
            most: None,
            slab: None,
            about: None,
        })
    }

    /// The requirement row of an assembly, which carries its own value and terms.
    fn of_heat(requirement: &JsonValue, slab: [f64; 2]) -> Option<Self> {
        let value = requirement.f64_field("nominal")?;
        let terms = requirement.get("terms").and_then(JsonValue::as_array)?;
        // An assembly and a cooling project name the same two verdicts differently.
        let outcome = match requirement.str_field("outcome")? {
            "pass" => "satisfied",
            "fail" => "violated",
            other => other,
        };
        Some(Self {
            unit: Unit::Watt,
            value,
            limit: requirement.f64_field("limit")?,
            spare: 0.0,
            outcome: outcome.to_owned(),
            terms: terms
                .iter()
                .filter_map(|row| Some((row.str_field("kind")?.to_owned(), row.f64_field("value"))))
                .collect(),
            best: None,
            joint: None,
            most: None,
            slab: Some(slab),
            about: None,
        })
    }

    /// How much the radiation left out of the run might cool the part, if it could change the decision.
    fn cooler(&self, assumed: &[Assumed]) -> Option<f64> {
        assumed.iter().find_map(|one| match one.effect {
            Effect::Cooler(most) if self.left() + most + self.known() > 0.0 => Some(most),
            _ => None,
        })
    }

    /// A machine reader needs the decision for the short file as well as the underlying metal.
    fn heatsink_json(&self, json: &mut String, assumed: &[Assumed]) {
        let outcome = match self.outcome.as_str() {
            "violated" if self.cooler(assumed).is_some() => "indeterminate",
            other => other,
        };
        json.push_str("{\"outcome\":");
        push_json_string(json, outcome);
        for (key, value) in [
            ("temperature_k", Some(self.value)),
            ("limit_k", Some(self.limit)),
            ("required_margin_k", Some(self.spare)),
            ("known_half_width_k", Some(self.known())),
            ("joint_rise_k", self.joint),
            ("joint_half_width_k", self.term("joint")),
            ("surface_half_width_k", self.term("surface")),
        ] {
            let _ = write!(json, ",\"{key}\":");
            if let Some(x) = value.filter(|x| x.is_finite()) {
                let _ = write!(json, "{x:?}");
            } else {
                json.push_str("null");
            }
        }
        json.push('}');
    }

    fn term(&self, kind: &str) -> Option<f64> {
        self.terms
            .iter()
            .find(|(name, _)| name == kind)
            .and_then(|(_, value)| *value)
    }
}

/// A temperature in the unit people read.
pub(crate) fn celsius(kelvin: f64) -> String {
    format!("{:.1} C", kelvin - 273.15)
}

/// The effect of one assumption, once the other values have been solved.
fn effect_line(
    effect: &Effect,
    answer: Option<&Answer>,
    tried: &[(String, Result<f64, String>)],
) -> String {
    match effect {
        Effect::Said(words) => words.clone(),
        Effect::Cooler(most) => format!(
            "it would only cool the part further, by about {} at most: that is a black surface in a room as cool as the air",
            Unit::Kelvin.difference(*most)
        ),
        Effect::Budget(kind) | Effect::Taken(kind, _) => {
            match (answer.map(|answer| (answer, answer.term(kind))), effect) {
                (Some((answer, Some(width))), _) => {
                    format!("worth up to {} in the answer", answer.unit.share(width))
                }
                (Some((answer, None)), Effect::Taken(_, worth)) => format!(
                    "nobody measured what it is worth; {} are assumed here",
                    answer.unit.share(answer.additional(kind, *worth))
                ),
                _ => "the run did not measure what it is worth".to_owned(),
            }
        }
        Effect::Try(_) => tried
            .iter()
            .map(|(label, change)| match change {
                Ok(dollars) if answer.is_some_and(|answer| answer.unit == Unit::Dollar) => {
                    format!("{label}: {dollars:+.0} $")
                }
                Ok(kelvin) => format!("{label}: {kelvin:+.2} C"),
                Err(why) => format!("{label}: not solved, {why}"),
            })
            .collect::<Vec<_>>()
            .join("; "),
    }
}

/// A line of a run's text output that tells a reader nothing: a hash, what was taken from an earlier run, a figure of
/// a shape study in joules, whose limit is that of the best shape and not the reader's, or that the run cannot tell yet,
/// which the answer says with the numbers. JSON output keeps them.
fn is_bookkeeping(line: &str) -> bool {
    line.split_once('=').is_some_and(|(key, value)| {
        key.starts_with("recompute")
            || matches!(key, "reused_stages" | "above_limit_percent")
            || (key.contains("compliance") && key.ends_with("_j"))
            || (key == "advice" && value.starts_with("Cannot tell yet"))
            || (key != "run" && value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit()))
    })
}

/// What stands in the place of an answer that cannot be read.
const NO_ANSWER: &str =
    "none: the run finished, but its report does not hold the number that was asked for";

/// Solves the full text of a changed part and returns the report of that run.
type Solve<'a> = dyn FnMut(&str) -> Result<JsonValue, String> + 'a;

/// Add the faces, the assumptions and the answer in words to the output of the finished run. In text the answer stands
/// last, where a terminal still shows it.
fn report(
    file: &Path,
    full: &Expanded,
    run: &JsonValue,
    solve: &mut Solve<'_>,
    mut out: CommandOutput,
    mode: OutputMode,
) -> CommandOutput {
    let mut answer = Answer::read(run, full.by);
    // Tried with one mesh throughout, so that a difference is the assumption's and not the mesh's.
    let quick = full
        .quick
        .as_deref()
        .filter(|_| full.tries() > 0)
        .map(|text| value_of(solve, text, full.by));
    let mut lines = Vec::with_capacity(full.assumed.len());
    for assumed in &full.assumed {
        let tried: Vec<(String, Result<f64, String>)> = match (&assumed.effect, &quick) {
            (Effect::Try(others), Some(Ok(base))) => others
                .iter()
                .map(|(label, text)| {
                    let change = text
                        .clone()
                        .and_then(|text| value_of(solve, &text, full.by))
                        .map(|value| value - base);
                    (label.clone(), change)
                })
                .collect(),
            (Effect::Try(others), Some(Err(why))) => others
                .iter()
                .map(|(label, _)| (label.clone(), Err(why.clone())))
                .collect(),
            _ => Vec::new(),
        };
        lines.push((
            assumed,
            effect_line(&assumed.effect, answer.as_ref(), &tried),
        ));
    }
    if let (Some(answer), Some(most)) = (&mut answer, &full.most) {
        answer.most = value_of(solve, most, full.by).ok();
    }
    let picture = folder(file).join("faces.svg");
    match mode {
        OutputMode::Text => {
            // The run's own `result` block would say the answer twice. Advice behind it stays.
            let mut inside = false;
            out.stdout = out
                .stdout
                .lines()
                .filter(|line| {
                    inside = *line == "result" || (inside && line.starts_with("  "));
                    !inside && !is_bookkeeping(line)
                })
                .flat_map(|line| [line, "\n"])
                .collect();
            let _ = writeln!(
                out.stdout,
                "\n{} of the {}, drawn in {}",
                match full.by {
                    By::Kitchen { .. } => "plan",
                    _ => "faces",
                },
                full.kind,
                picture.display()
            );
            for face in &full.faces {
                let _ = writeln!(out.stdout, "  {}", face_line(face));
            }
            let _ = writeln!(
                out.stdout,
                "assumed, because {} does not say it",
                file.file_name().unwrap_or_default().to_string_lossy()
            );
            for (assumed, effect) in &lines {
                let _ = writeln!(
                    out.stdout,
                    "  {}: {}\n    from {}\n    {effect}\n    to change it: {}",
                    assumed.what, assumed.value, assumed.source, assumed.write
                );
            }
            let words = answer.as_ref().map_or_else(
                || NO_ANSWER.to_owned(),
                |answer| in_words(answer, &full.assumed),
            );
            let _ = writeln!(out.stdout, "answer\n  {words}");
            if let (By::Study(_), Some(run)) = (
                full.by,
                crate::extract_run_id_from_output(&out.stdout, mode),
            ) {
                let _ = writeln!(out.stdout, "  to see the shape: frankensim report {run}");
            }
            if matches!(full.by, By::Kitchen { .. }) {
                for note in crate::run_answer::kitchen_lines(run) {
                    let _ = writeln!(out.stdout, "  {note}");
                }
            }
        }
        OutputMode::Json => {
            let mut json = String::from("{\"faces\":[");
            for (at, face) in full.faces.iter().enumerate() {
                let _ = write!(json, "{}{{\"name\":", if at == 0 { "" } else { "," });
                push_json_string(&mut json, &face.name);
                let _ = write!(json, ",\"area_m2\":{:?},\"says\":", face.area_m2);
                push_json_string(&mut json, &face.says);
                json.push('}');
            }
            json.push_str("],\"picture\":");
            push_json_string(&mut json, &picture.display().to_string());
            json.push_str(",\"answer\":");
            let words = answer.as_ref().map_or_else(
                || NO_ANSWER.to_owned(),
                |answer| in_words(answer, &full.assumed),
            );
            push_json_string(&mut json, &words);
            if let (By::Cooling(_), Some(answer)) = (full.by, &answer) {
                json.push_str(",\"heatsink\":");
                answer.heatsink_json(&mut json, &full.assumed);
            }
            json.push_str(",\"assumed\":[");
            for (at, (assumed, effect)) in lines.iter().enumerate() {
                json.push_str(if at == 0 { "{" } else { ",{" });
                for (at, (key, value)) in [
                    ("what", assumed.what),
                    ("value", &assumed.value),
                    ("source", &assumed.source),
                    ("effect", effect),
                    ("write", assumed.write),
                ]
                .into_iter()
                .enumerate()
                {
                    let _ = write!(json, "{}\"{key}\":", if at == 0 { "" } else { "," });
                    push_json_string(&mut json, value);
                }
                json.push('}');
            }
            json.push_str("]}");
            inject_json_field(&mut out.stdout, "short_file", &json);
        }
    }
    out
}

fn value_of(solve: &mut Solve<'_>, text: &str, by: By) -> Result<f64, String> {
    let report = solve(text)?;
    Answer::read(&report, by)
        .map(|answer| answer.value)
        .ok_or_else(|| "its report has no answer".to_owned())
}

/// `The hottest point is 31.4 C. The limit is 75.0 C, so 43.6 C are left. That holds with ...`
///
/// An error that nobody measured never decides the answer. If `assumed` gives it a size, the words say what would follow.
fn in_words(answer: &Answer, assumed: &[Assumed]) -> String {
    let left = answer.left();
    let over = answer.unit.difference(-left);
    let known = answer.known();
    let open: Vec<&str> = answer
        .terms
        .iter()
        .filter(|(_, value)| value.is_none())
        .map(|(kind, _)| match kind.as_str() {
            "discretization" => "the mesh",
            "parameters" => "the material's numbers",
            "poisson" => "the Poisson ratio",
            "model-form" => "the model",
            "shares" => "how hard the appliances run",
            "joint" => "the joint",
            kind => crate::run_answer::error_of(kind),
        })
        .collect();
    let unit = answer.unit;
    let taken: Option<f64> = answer
        .terms
        .iter()
        .filter(|(_, value)| value.is_none())
        .map(|(kind, _)| {
            assumed.iter().find_map(|one| match one.effect {
                Effect::Taken(row, worth) if row == kind => Some(answer.additional(kind, worth)),
                _ => None,
            })
        })
        .sum();
    let cooler = answer.cooler(assumed);
    let yes = if left < 0.0 { "no" } else { "yes" };
    let then = match (taken, cooler) {
        (_, Some(most)) if left < 0.0 => format!(
            "; radiation, which is left out, could take off up to about {}",
            unit.difference(most)
        ),
        (Some(taken), _) => {
            let size = unit.difference(taken);
            if left.abs() > known + taken {
                format!("; if that is no more than the {size} assumed above, the answer is {yes}")
            } else {
                format!("; with the {size} assumed above for it, the limit is still in doubt")
            }
        }
        (None, _) if left.abs() > known => {
            let error = if open.len() == 1 {
                "that error is"
            } else {
                "those errors are together"
            };
            let room = unit.difference(left.abs() - known);
            format!("; the answer is {yes} unless {error} more than {room}")
        }
        (None, _) => String::new(),
    };
    let spare = if answer.spare > 0.0 {
        format!(" with {} to spare", unit.difference(answer.spare))
    } else {
        String::new()
    };
    let metal = answer.joint.map_or_else(String::new, |rise| {
        format!(" (the metal under it {})", celsius(answer.value - rise))
    });
    let what = match unit {
        _ if answer.about.is_some() => answer.about.map_or("", |(what, _)| what),
        Unit::Kelvin if answer.joint.is_some() => "the source reaches",
        Unit::Kelvin => "the hottest point is",
        Unit::Watt => "the heat that passes is",
        Unit::Metre => "the loaded side gives way by",
        Unit::Dollar => "the month's bill is",
    };
    let mut words = format!(
        "{what} {}{metal}, and it has to stay {} {}{spare}: ",
        unit.value(answer.value),
        if answer.floor() { "above" } else { "below" },
        unit.value(answer.limit)
    );
    let left = if left < 0.0 {
        format!(
            "it is {over} {}",
            if answer.floor() { "short" } else { "over" }
        )
    } else {
        format!("{} are left", unit.difference(left))
    };
    let known = unit.difference(known);
    words += &match answer.outcome.as_str() {
        "satisfied" => {
            format!("yes, {left} and the known errors add up to {known}")
        }
        "violated" => match (unit, cooler) {
            (Unit::Kelvin, Some(most)) => format!(
                "not decided, it is {over} too hot without radiation, which could take off up to about {}",
                unit.difference(most)
            ),
            (Unit::Kelvin, None) if answer.floor() => format!("no, it is {over} too cold"),
            (Unit::Kelvin, None) => format!("no, it is {over} too hot"),
            (Unit::Watt, _) if answer.floor() => format!("no, it is {over} too little"),
            (Unit::Watt | Unit::Metre | Unit::Dollar, _) => {
                format!("no, it is {over} too much")
            }
        },
        _ if open.is_empty() => {
            format!("not decided, {left} and the known errors add up to {known}")
        }
        _ if unit == Unit::Dollar => {
            let rests = if answer.terms.iter().any(|(kind, _)| kind == TOLD) {
                "it rests on how hard the line `runs` says the appliances run".to_owned()
            } else if answer.terms.iter().any(|(kind, _)| kind == PARTLY_TOLD) {
                "the bill uses assumptions for the power shares missing from `runs`".to_owned()
            } else {
                format!("nobody measured {}", open.join(" and "))
            };
            let most = answer.most.filter(|_| answer.left() >= 0.0);
            let most = most.map_or_else(String::new, |most| {
                let mut words = format!(
                    "; at full rated power whenever they are on they would make {}",
                    unit.value(most)
                );
                let room = answer.limit - most;
                if room > 0.0 {
                    let _ = write!(
                        words,
                        ", so the answer is yes unless the rest of a real bill (hood fan, hot water, light, air \
                         conditioning, fixed charge, tax) takes more than {}",
                        unit.value(room)
                    );
                }
                words
            });
            format!("not decided, {left}, and {rests}{most}")
        }
        _ if answer.terms.iter().all(|(_, width)| width.is_none()) => format!(
            "not decided, {left}, and nobody measured the error of {}{then}",
            open.join(" and ")
        ),
        _ => format!(
            "not decided, {left}, the known errors add up to {known}, and nobody measured the error of {}{then}",
            open.join(" and ")
        ),
    };
    if let Some(best) = answer.best {
        // Rounded down to a micrometre, so that the promise stays true.
        let least = Unit::Metre.value((best * 1e6).floor() * 1e-6);
        let _ = write!(
            words,
            "; no other shape of this much material gives way by less than {least}"
        );
    }
    if let Some([thick, width]) = answer.slab {
        // The heat goes with one over the thickness, as long as the edges are small beside the faces.
        let thick_for = |heat: f64| thick * heat / answer.limit;
        let even = thick_for(answer.value);
        if even <= width {
            let _ = write!(
                words,
                "; a slab of {} lets {} pass",
                Unit::Metre.value(even),
                unit.value(answer.limit)
            );
            let safe = taken.map(|taken| thick_for(answer.value + answer.known() + taken));
            if let Some(safe) = safe.filter(|safe| (thick..=width).contains(safe)) {
                // Rounded up to a tenth of a millimetre, so that the promise stays true.
                let _ = write!(
                    words,
                    ", and one of {:.1} mm no more than that even with the errors above",
                    (safe * 1e4).ceil() * 0.1
                );
            }
        }
    }
    if answer.unit == Unit::Metre && answer.term("discretization").is_none() {
        // One such bracket on 32, 64 and 128 cells per side: 2238.9, 2316.9 and 2374.0 J, and 2529 J by their trend.
        words.push_str("; a coarse grid makes a shape too stiff, and one bracket bent 13 % further on finer ones");
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder_for(name: &str) -> PathBuf {
        let folder =
            std::env::temp_dir().join(format!("frankensim-short-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    fn words(words: &[&str]) -> Vec<OsString> {
        words.iter().map(OsString::from).collect()
    }

    /// A finished run whose first requirement keeps `value` below 348.15 K, 5 K to spare.
    fn finished(value: f64, outcome: &str, mesh: &str) -> JsonValue {
        JsonValue::parse(&format!(
            "{{\"requirements\":[{{\"qoi\":\"temperature-max\",\"effective_limit\":348.15,\"required_margin\":5.0,\
             \"outcome\":\"{outcome}\"}}],\"qois\":[{{\"name\":\"temperature-max\",\"value\":{value:?}}}],\
             \"budget_terms\":[{{\"qoi\":\"temperature-max\",\"kind\":\"parameters\",\"value\":0.25}},\
             {{\"qoi\":\"temperature-max\",\"kind\":\"discretization\",\"value\":{mesh}}}]}}"
        ))
        .unwrap()
    }

    #[test]
    fn a_short_file_never_silently_drops_its_last_requirement() {
        let dir = folder_for("whole-file");
        let slab = include_str!("short_form/slab.txt");
        let comment = "x".repeat(MAX_BYTES as usize - slab.len() - 3);
        let full = format!("{slab}\n#{comment}\n");
        let exact = dir.join("exact.txt");
        std::fs::write(&exact, &full).unwrap();
        assert_eq!(short_text(&exact).unwrap().unwrap(), full);
        for (name, tail) in [
            ("one", "!"),
            ("utf8", "°"),
            ("limit", "keep heat below 0.01 W"),
        ] {
            let file = dir.join(format!("{name}.txt"));
            std::fs::write(&file, format!("{full}{tail}")).unwrap();
            let args = vec!["run".into(), file.clone().into_os_string()];
            let run = open(args, OutputMode::Text).unwrap_err();
            let check = validate(&file, OutputMode::Text).unwrap();
            for result in [run, check] {
                assert_eq!(result.exit_code, exit::INPUT);
                assert!(result.stderr.contains("64 KiB"), "{}", result.stderr);
            }
            assert!(!folder(&file).exists());
        }
        let table = dir.join("responses.csv");
        std::fs::write(&table, format!("frequency_hz,a_re,a_im\n{full}")).unwrap();
        assert!(short_text(&table).is_none());
    }

    #[test]
    fn only_a_file_that_starts_with_a_kind_is_short() {
        assert_eq!(
            kind_of("# mine\n\nHeatsink   # for the board\n material x"),
            Some("heatsink")
        );
        for other in [
            "",
            "(fsim-project :version 18)",
            "{\"heatsink\": 1}",
            "heatsink-fan 3",
            "heatsinks",
        ] {
            assert_eq!(kind_of(other), None, "{other}");
        }
        for named in ["heatsink dense", "# mine\nHeatsink: dense\n base"] {
            let why = read(Path::new("/nowhere/part.txt"), named).unwrap_err();
            assert!(why.what.contains("dense"), "{why:?}");
            assert!(why.fix.contains("`heatsink` alone"), "{why:?}");
        }
    }

    #[test]
    fn changing_a_short_file_cannot_silently_change_the_question() {
        let file = Path::new("example.txt");
        for (_, text) in &KINDS[..4] {
            read(file, text).unwrap();
        }
        for (kind, line, word) in [
            ("heatsink", "keep hottest point above 75 C", "above"),
            ("heatsink", "keep coldest point below 75 C", "coldest"),
            ("heatsink", "keep average below 75 C", "average"),
            (
                "heatsink",
                "keep hottest point below 75 C, 2 C to spare, 4 C to spare",
                "4 C",
            ),
            ("heatsink", "heat 3 W, 50 %", "50 %"),
            ("heatsink", "heat 3 W and 5 W under the base", "5 W"),
            ("heatsink", "heat 3 W on 2 chips", "chips"),
            ("heatsink", "heat 3 W per fin", "per fin"),
            ("heatsink", "heat 3 W for 10 minutes", "minutes"),
            ("heatsink", "heat 3 W on the left and right", "right"),
            ("heatsink", "air 20 C, no fan 2 L/s", "no fan"),
            ("heatsink", "air 20 C, two fans 2 L/s", "two"),
            ("heatsink", "air 20 C, 30 C, fan 2 L/s", "30 C"),
            ("heatsink", "fins 4 pins, 6 mm thick, 20 mm high", "pins"),
            (
                "heatsink",
                "fins 4, 6 mm thick, 7 mm wide, 20 mm high",
                "7 mm",
            ),
            ("heatsink", "material alloy, 25 W/mK, 5 %, 25 %", "25 %"),
            ("bracket", "load 2 kN sideways over 25 mm", "sideways"),
            ("bracket", "load 2 kN upwards over 25 mm", "upwards"),
            ("bracket", "use at least 45 % of the plate", "least"),
            ("bracket", "keep twist below 0.1 mm", "twist"),
            ("bracket", "material 70 GPa, 90 GPa, poisson 0.3", "90 GPa"),
            (
                "bracket",
                "material shear modulus 70 GPa, poisson 0.3",
                "shear",
            ),
            ("bracket", "material 70 GPa bulk, poisson 0.3", "bulk"),
            (
                "bracket",
                "material 70 GPa, poisson 0.3, orthotropic",
                "orthotropic",
            ),
            // The names of cards hold these numbers too: one file ends in `1-3`, and many cards have a `rev 0`.
            ("slab", "material mild steel, 3 %", "3 %"),
            ("slab", "material mild steel 3 %", "3 %"),
            ("bracket", "material aluminum 2024-T3, 0 %", "0 %"),
            ("wall", "layer 12 mm plywood, 10 %", "10 %"),
            ("heatsink", "material aluminum 6061-T6, 3 %, 5 %", "3 %"),
            (
                "heatsink",
                "heat 3 W on 20 x 20 mm in the metal",
                "in the metal",
            ),
            (
                "heatsink",
                "fins 3, 6 mm thick, 20 mm high, 2 mm gap from the edge",
                "edge",
            ),
            ("bracket", "load 2 kN 25 mm down", "25 mm"),
            ("bracket", "load 2 kN at 25 mm", "25 mm"),
            ("slab", "warm side 34 C air", "air"),
            ("slab", "size two of 600 x 400 x 20 mm", "two"),
            ("kitchen", "open 10:00 to 22:00 weekdays", "weekdays"),
            (
                "kitchen",
                "open 10:00 to 22:00, 24 days a month, 21 days a month",
                "21 days",
            ),
            (
                "kitchen",
                "price 0.14 $/kWh, 0.32 $/kWh, 1.35 $/therm",
                "0.32",
            ),
            ("kitchen", "keep annual bill below 4000 $", "annual"),
            (
                "kitchen",
                "open 10:00 to 22:00, 20 to 26 days a month",
                "20 to 26",
            ),
            (
                "kitchen",
                "open 10:00 to 22:00, busy 10 days a month",
                "busy 10",
            ),
            ("kitchen", "open 10:00 to 22:00, 1 day in 2", "1 day in 2"),
            ("kitchen", "price peak 0.32 $/kWh, 1.35 $/therm", "peak"),
            (
                "kitchen",
                "price 0.14 $/kWh, gas 18 $/kW, 1.35 $/therm",
                "gas 18",
            ),
        ] {
            let template = KINDS.iter().find(|(name, _)| *name == kind).unwrap().1;
            let mut rows: Vec<_> = template.lines().collect();
            let key = line.split_whitespace().next();
            let at = rows
                .iter()
                .position(|row| row.split_whitespace().next() == key)
                .unwrap();
            rows[at] = line;
            let refused = read(file, &rows.join("\n")).expect_err(line);
            assert_eq!(refused.line, Some(at + 1), "{line}: {refused:?}");
            assert!(
                refused.what.contains(word) && !refused.fix.is_empty(),
                "{line}: {refused:?}"
            );
        }
    }

    #[test]
    fn a_line_twice_and_a_line_nobody_knows_are_refused() {
        let template = KINDS[0].1;
        let count = template.lines().count();
        let twice = read(
            Path::new("a.txt"),
            &format!("{template}\nkeep hottest point below 80 C\n"),
        )
        .unwrap_err();
        assert!(twice.what.contains("`keep` is given twice"), "{twice:?}");
        assert!(twice.line.is_some_and(|line| line > count), "{twice:?}");
        let unknown =
            read(Path::new("a.txt"), &format!("{template}\ncolour: black\n")).unwrap_err();
        assert!(unknown.what.contains("no `colour`"), "{unknown:?}");
        assert!(unknown.fix.contains("insulated"), "{unknown:?}");
        let shown = unknown.diagnostic("run", Path::new("a.txt")).message;
        assert!(
            shown.starts_with("line ") && shown.contains("`a.txt`"),
            "{shown}"
        );
    }

    #[test]
    fn a_full_file_that_somebody_changed_is_never_written_over() {
        let folder = folder_for("changed");
        let file = folder.join("mine.txt");
        assert_eq!(
            new_file("heatsink", &file, OutputMode::Text).exit_code,
            exit::SUCCESS
        );
        let line = ["run", file.to_str().unwrap()];
        let full = PathBuf::from(&open(words(&line), OutputMode::Text).unwrap().0[1]);
        let first = std::fs::read_to_string(&full).unwrap();

        // Another short file replaces what the program wrote itself.
        let short = std::fs::read_to_string(&file).unwrap();
        assert!(short.contains("20 mm high"), "{short}");
        std::fs::write(&file, short.replace("20 mm high", "21 mm high")).unwrap();
        open(words(&line), OutputMode::Text).unwrap();
        let second = std::fs::read_to_string(&full).unwrap();
        assert_ne!(first, second);

        let mine = format!("; my own line\n{second}");
        std::fs::write(&full, &mine).unwrap();
        std::fs::write(&file, &short).unwrap();
        let refused = open(words(&line), OutputMode::Text).unwrap_err();
        assert_eq!(refused.exit_code, exit::INPUT);
        assert!(
            refused.stderr.contains("was changed since") && refused.stderr.contains("mine.fsim"),
            "{}",
            refused.stderr
        );
        assert_eq!(std::fs::read_to_string(&full).unwrap(), mine);

        std::fs::rename(&full, folder.join("kept.fsim")).unwrap();
        open(words(&line), OutputMode::Text).unwrap();
        assert_eq!(std::fs::read_to_string(&full).unwrap(), first);
    }

    #[test]
    fn a_new_file_opens_and_its_full_files_are_written_once() {
        let folder = folder_for("new");
        let file = folder.join("mine.txt");
        let made = new_file("heatsink", &file, OutputMode::Text);
        assert_eq!(made.exit_code, exit::SUCCESS, "{}", made.stderr);
        assert!(
            made.stdout.contains("next=frankensim run "),
            "{}",
            made.stdout
        );
        assert_ne!(
            new_file("heatsink", &file, OutputMode::Text).exit_code,
            exit::SUCCESS
        );
        let other = new_file("teapot", &folder.join("pot.txt"), OutputMode::Text);
        assert_eq!(other.exit_code, exit::USAGE);
        assert!(other.stderr.contains("heatsink") || other.stdout.contains("heatsink"));

        let name = file.to_str().unwrap();
        let (args, short) = open(words(&["run", name, "mine.db"]), OutputMode::Text).unwrap();
        let full = PathBuf::from(&args[1]);
        assert_eq!(full, folder.join("mine-full/mine.fsim"));
        assert_eq!(args[2], "mine.db");
        let text = std::fs::read_to_string(&full).unwrap();
        assert_eq!(short.unwrap().full.files[0].1, text.as_bytes());
        for beside in [
            "shape.stl",
            "aluminum-6061-t6-mil-hdbk-5j.fsmcdpk",
            "faces.svg",
        ] {
            assert!(full.with_file_name(beside).is_file(), "{beside}");
        }

        let shown = open(
            words(&["--json", "run", name, "--show-full"]),
            OutputMode::Json,
        )
        .unwrap_err();
        let shown = JsonValue::parse(&shown.stdout).unwrap();
        assert_eq!(shown.str_field("full"), Some(text.as_str()));

        let checked = validate(&file, OutputMode::Text).unwrap();
        assert_eq!(checked.exit_code, exit::SUCCESS);
        assert!(
            checked
                .stdout
                .contains("face=bottom 48.00 cm2, 3 W enter here"),
            "{}",
            checked.stdout
        );
        assert!(
            checked.stdout.contains("assumed=radiation: none"),
            "{}",
            checked.stdout
        );
        let checked = validate(&file, OutputMode::Json).unwrap();
        let checked = JsonValue::parse(&checked.stdout).unwrap();
        assert!(
            checked
                .get("face")
                .and_then(JsonValue::as_array)
                .is_some_and(|faces| faces.len() >= 4)
        );
    }

    #[test]
    fn any_other_command_line_comes_back_unchanged() {
        let folder = folder_for("other");
        let project = folder.join("a.fsim");
        std::fs::write(&project, "(fsim-project :version 18)").unwrap();
        let short = folder.join("a.txt");
        std::fs::write(&short, KINDS[0].1).unwrap();
        for args in [
            words(&["run", project.to_str().unwrap()]),
            words(&["explain", short.to_str().unwrap()]),
            words(&["run", "no such file"]),
            words(&["run"]),
            words(&[]),
        ] {
            assert_eq!(open(args.clone(), OutputMode::Text), Ok((args, None)));
        }
        assert_eq!(validate(&project, OutputMode::Text), None);
    }

    #[test]
    fn the_answer_is_said_in_words() {
        assert_eq!(Unit::Kelvin.difference(0.039_286_1), "0.03929 C");
        assert_eq!(Unit::Kelvin.share(0.000_42), "0.00042 C");
        assert_eq!(Unit::Metre.difference(0.34e-6), "0.00034 mm");
        for (value, outcome, mesh, says) in [
            (
                304.55,
                "satisfied",
                "0.01",
                "31.4 C, and it has to stay below 75.0 C with 5.0 C to spare: yes, 38.6 C are left",
            ),
            (353.15, "violated", "0.01", "no, it is 10.0 C too hot"),
            (
                343.1,
                "indeterminate",
                "0.01",
                "not decided, 0.05 C are left and the known errors add up to 0.3 C",
            ),
            (
                304.55,
                "indeterminate",
                "null",
                "nobody measured the error of the mesh",
            ),
        ] {
            let words = in_words(
                &Answer::read(
                    &finished(value, outcome, mesh),
                    By::Cooling(Beside::default()),
                )
                .unwrap(),
                &[],
            );
            assert!(words.contains(says), "{words}");
        }
    }

    /// 10 C too hot, with 0.26 C of known errors.
    #[test]
    fn a_part_that_could_radiate_enough_is_not_told_no() {
        let run = finished(353.15, "violated", "0.01");
        let answer = Answer::read(&run, By::Cooling(Beside::default())).unwrap();
        let say = |answer: &Answer, most: f64| {
            let assumed = Assumed {
                what: "radiation",
                value: String::new(),
                source: String::new(),
                write: "",
                effect: Effect::Cooler(most),
            };
            let mut json = String::new();
            answer.heatsink_json(&mut json, std::slice::from_ref(&assumed));
            let decision = JsonValue::parse(&json).unwrap();
            let words = in_words(answer, &[assumed]);
            assert_eq!(
                decision.str_field("outcome") == Some("indeterminate"),
                words.contains("not decided")
            );
            words
        };
        let open = say(&answer, 12.0);
        assert!(
            open.ends_with("not decided, it is 10.0 C too hot without radiation, which could take off up to about 12.0 C"),
            "{open}"
        );
        assert!(say(&answer, 9.8).contains("not decided"));
        assert!(say(&answer, 9.7).ends_with("no, it is 10.0 C too hot"));
        // It cannot spoil a yes.
        let run = finished(304.55, "satisfied", "0.01");
        let answer = Answer::read(&run, By::Cooling(Beside::default())).unwrap();
        assert!(say(&answer, 12.0).contains(": yes, 38.6 C are left"));
    }

    /// 10 C too hot or 38.6 C to spare, with 0.26 C of errors of the run's own.
    #[test]
    fn the_error_of_the_surface_can_take_a_verdict_back() {
        let say = |value: f64, outcome: &str, surface: f64| {
            let beside = Beside {
                joint: None,
                surface: Some(surface),
            };
            let run = finished(value, outcome, "0.01");
            let answer = Answer::read(&run, By::Cooling(beside)).unwrap();
            assert_eq!((answer.value, answer.limit), (value, 348.15));
            in_words(&answer, &[])
        };
        for (value, outcome, sure) in [
            (
                304.55,
                "satisfied",
                ": yes, 38.6 C are left and the known errors add up to 1.3 C",
            ),
            (353.15, "violated", ": no, it is 10.0 C too hot"),
        ] {
            let words = say(value, outcome, 1.0);
            assert!(words.ends_with(sure), "{words}");
            let words = say(value, outcome, 39.0);
            assert!(words.contains("not decided"), "{words}");
            assert!(
                words.ends_with("the known errors add up to 39.3 C"),
                "{words}"
            );
        }
    }

    /// The run judges the metal against 75 C less the step across the joint, and has 0.26 C of errors of its own.
    #[test]
    fn a_joint_puts_the_source_above_the_metal_and_its_error_into_the_verdict() {
        let say = |value: f64, outcome: &str, error: Option<f64>| {
            let joint = Joint { rise: 10.0, error };
            let run = finished(value, outcome, "0.01");
            let beside = Beside {
                joint: Some(joint),
                surface: None,
            };
            let answer = Answer::read(&run, By::Cooling(beside)).unwrap();
            assert_eq!(answer.value, value + 10.0);
            assert_eq!(answer.limit, 358.15, "the reader's limit is back");
            let mut json = String::new();
            answer.heatsink_json(&mut json, &[]);
            let decision = JsonValue::parse(&json).unwrap();
            assert_eq!(decision.f64_field("joint_rise_k"), Some(10.0));
            assert_eq!(decision.f64_field("joint_half_width_k"), error);
            assert_eq!(decision.f64_field("temperature_k"), Some(value + 10.0));
            assert_eq!(decision.f64_field("limit_k"), Some(358.15));
            if error.is_none() {
                assert_eq!(decision.str_field("outcome"), Some("indeterminate"));
            }
            let assumed = Assumed {
                what: "the joint",
                value: String::new(),
                source: String::new(),
                write: "",
                effect: Effect::Taken("joint", 10.0),
            };
            in_words(&answer, &[assumed])
        };
        // 38.6 C are left for the metal, and as many for the source.
        let yes = say(304.55, "satisfied", Some(3.0));
        assert!(
            yes.starts_with("the source reaches 41.4 C (the metal under it 31.4 C), and it has to stay below 85.0 C"),
            "{yes}"
        );
        assert!(
            yes.ends_with("yes, 38.6 C are left and the known errors add up to 3.3 C"),
            "{yes}"
        );
        // 2 C either way: enough for the metal's 0.26 C, and not for 3 C more.
        for (value, outcome) in [(341.15, "satisfied"), (345.15, "violated")] {
            let sure = say(value, outcome, Some(0.1));
            assert!(!sure.contains("not decided"), "{sure}");
            let open = say(value, outcome, Some(3.0));
            assert!(open.contains("not decided"), "{open}");
        }
        // An error that nobody states decides nothing, and what would follow from it is said.
        let open = say(304.55, "satisfied", None);
        assert!(
            open.contains("nobody measured the error of the joint; if that is no more than the 10.0 C assumed above, the answer is yes"),
            "{open}"
        );
        assert!(say(341.15, "satisfied", None).contains("the limit is still in doubt"));
    }

    /// The rows that the run of the slab template wrote, with another value and verdict where a case needs it.
    #[test]
    fn the_heat_through_a_slab_is_said_in_words() {
        for (value, outcome, model, says) in [
            (
                8.050_524,
                "pass",
                "0.00805",
                "the heat that passes is 8.05 W, and it has to stay below 10.0 W: yes, 1.95 W are left and the known \
                 errors add up to 0.315 W",
            ),
            (12.5, "fail", "0.0125", "no, it is 2.50 W too much"),
            (
                12.5,
                "indeterminate",
                "null",
                "not decided, it is 2.50 W over, the known errors add up to 0.307 W, and nobody measured the error of \
                 the model; the answer is no unless that error is more than 2.19 W",
            ),
            (
                8.050_524,
                "indeterminate",
                "null",
                "not decided, 1.95 W are left, the known errors add up to 0.307 W, and nobody measured the error of \
                 the model; the answer is yes unless that error is more than 1.64 W",
            ),
        ] {
            let kept = JsonValue::parse(&format!(
                "{{\"requirements\":[{{\"id\":\"heat_limit\",\"qoi\":\"heat.final\",\"unit\":\"W\",\"limit\":10.0,\
                 \"nominal\":{value:?},\"outcome\":\"{outcome}\",\"terms\":[\
                 {{\"kind\":\"geometry\",\"state\":\"measured\",\"value\":0.1038743254627249}},\
                 {{\"kind\":\"parameters\",\"state\":\"measured\",\"value\":0.12075786000000122}},\
                 {{\"kind\":\"boundary-conditions\",\"state\":\"measured\",\"value\":0.08275156185464641}},\
                 {{\"kind\":\"model-form\",\"value\":{model}}}]}}]}}"
            ))
            .unwrap();
            let by = By::Assembly {
                thick: 0.02,
                width: 0.4,
            };
            let answer = Answer::read(&kept, by).unwrap();
            let words = in_words(&answer, &[]);
            assert!(words.contains(says), "{words}");
            // Twice the heat needs twice the thickness.
            let even = format!("; a slab of {:.1} mm lets 10.0 W pass", 2.0 * value);
            assert!(words.contains(&even), "{words}");
            assert_eq!(
                effect_line(&Effect::Budget("parameters"), Some(&answer), &[]),
                "worth up to 0.121 W in the answer"
            );
        }
    }

    #[test]
    fn a_pipe_assumes_only_the_unstated_part_of_the_heat_error() {
        // The foam's stated range accounts for almost all of the conductivity budget.
        let kept = JsonValue::parse(r#"{
            "qois":[{"name":"heat","value":77.3}],
            "requirements":[{"qoi":"heat","effective_limit":100,"required_margin":0,"outcome":"indeterminate"}],
            "budget_terms":[{"qoi":"heat","kind":"parameters","value":null,"stated_part":6.924769460005251}]
        }"#).unwrap();
        let answer = Answer::read(&kept, By::Layers).unwrap();
        let copper = Assumed {
            what: "conductivity",
            value: "pure copper".to_owned(),
            source: String::new(),
            write: "",
            effect: Effect::Taken("parameters", 6.924_822_273_585_704),
        };
        let line = effect_line(&copper.effect, Some(&answer), &[]);
        let words = in_words(&answer, &[copper]);
        assert!(line.contains("5.281e-5 W are assumed here"), "{line}");
        assert!(words.contains("5.281e-5 W assumed above"), "{words}");
        assert!(
            words.contains("not decided") && words.contains("6.92 W"),
            "{words}"
        );
    }

    #[test]
    fn an_assumed_error_never_decides_but_its_consequence_is_said() {
        let stainless = |value: f64, worth: f64| {
            let answer = Answer {
                unit: Unit::Watt,
                value,
                limit: 20_000.0,
                spare: 0.0,
                outcome: "indeterminate".to_owned(),
                terms: vec![
                    ("geometry".to_owned(), Some(356.0)),
                    ("parameters".to_owned(), None),
                ],
                best: None,
                joint: None,
                most: None,
                slab: None,
                about: None,
            };
            let assumed = Assumed {
                what: "conductivity",
                value: String::new(),
                source: String::new(),
                write: "",
                effect: Effect::Taken("parameters", worth),
            };
            let line = effect_line(&assumed.effect, Some(&answer), &[]);
            assert!(line.starts_with("nobody measured"), "{line}");
            in_words(&answer, &[assumed])
        };
        for (value, worth, says) in [
            (14_957.0, 1_496.0, "1496 W assumed above, the answer is yes"),
            (25_000.0, 2_500.0, "2500 W assumed above, the answer is no"),
            // 1000 W are left, and 356 W + 1900 W could use them up.
            (19_000.0, 1_900.0, "the limit is still in doubt"),
        ] {
            let words = stainless(value, worth);
            assert!(words.contains("not decided"), "{words}");
            assert!(words.ends_with(says), "{words}");
        }
    }

    #[test]
    fn a_misspelled_first_word_is_named_with_its_line() {
        for (typed, slip) in [
            ("sizee", true),
            ("siz", true),
            ("sise", true),
            ("szie", true),
            ("ize", true),
            ("size", false),
            ("sides", false),
            ("", false),
        ] {
            assert_eq!(one_slip(typed, "size"), slip, "{typed}");
        }
        let (_, slab) = KINDS.iter().find(|(kind, _)| *kind == "slab").unwrap();
        let refused = read(Path::new("a.txt"), &slab.replacen("size ", "sizee ", 1)).unwrap_err();
        assert!(refused.line.is_some(), "{refused:?}");
        assert!(
            refused.what.contains("a slab has no `sizee`"),
            "{refused:?}"
        );
        assert!(refused.fix.starts_with("write `size "), "{refused:?}");
    }

    #[test]
    fn a_slab_that_lets_too_much_pass_says_how_thick_it_has_to_be() {
        // 30 mm of dry plywood between 60 C and 20 C, half a metre by 0.4 m.
        let words = |limit: f64| {
            let answer = Answer {
                unit: Unit::Watt,
                value: 29.8,
                limit,
                spare: 0.0,
                outcome: "indeterminate".to_owned(),
                terms: vec![
                    ("geometry".to_owned(), Some(0.435)),
                    ("parameters".to_owned(), None),
                ],
                best: None,
                joint: None,
                most: None,
                slab: Some([0.03, 0.4]),
                about: None,
            };
            let assumed = Assumed {
                what: "conductivity",
                value: String::new(),
                source: String::new(),
                write: "",
                effect: Effect::Taken("parameters", 2.98),
            };
            in_words(&answer, &[assumed])
        };
        // 30 mm x 29.8 / 15 = 59.6 mm, and x 33.215 / 15 = 66.43 mm.
        let says = "a slab of 59.6 mm lets 15.0 W pass, and one of 66.5 mm no more than that even with the errors above";
        assert!(words(15.0).ends_with(says), "{}", words(15.0));
        // Thin enough already with every error, and thicker than the slab is wide.
        assert!(
            words(60.0).ends_with("a slab of 14.9 mm lets 60.0 W pass"),
            "{}",
            words(60.0)
        );
        assert!(!words(2.0).contains("a slab of"), "{}", words(2.0));
    }

    #[test]
    fn an_assumption_is_worth_the_difference_of_two_solves() {
        let file = Path::new("a.txt");
        let full = read(file, KINDS[0].1).unwrap();
        let quick = full.quick.clone().unwrap();
        let out = |mode: OutputMode| {
            let mut solved = Vec::new();
            let mut solve = |text: &str| {
                solved.push(text.to_owned());
                // Every other value makes the part 2 C hotter; cooling every face cannot be solved.
                if !text.contains("insulated-1") {
                    Err("no such mesh".to_owned())
                } else {
                    Ok(finished(
                        if text == quick { 304.0 } else { 306.0 },
                        "indeterminate",
                        "null",
                    ))
                }
            };
            let run = CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: match mode {
                    OutputMode::Text => format!(
                        "run=1\nplan_hash={0}\nrecompute.0=stage=admit input_hash={0}\n",
                        "0f".repeat(32)
                    ),
                    OutputMode::Json => "{\"run\":\"1\"}\n".to_owned(),
                },
                stderr: String::new(),
            };
            let out = report(
                file,
                &full,
                &finished(304.55, "satisfied", "0.01"),
                &mut solve,
                run,
                mode,
            );
            assert_eq!(solved.len(), full.tries());
            assert_eq!(solved[0], quick);
            out.stdout
        };
        let text = out(OutputMode::Text);
        assert!(text.starts_with("run=1\n\nfaces of the "), "{text}");
        let (_, last) = text.split_once("\nanswer\n").unwrap();
        assert_eq!(last.lines().count(), 1, "the answer stands last: {text}");
        assert!(last.contains("31.4 C"), "{text}");
        for says in [
            "bottom 48.00 cm2, 3 W enter here",
            "31.4 C",
            "half of it: +2.00 C; twice as much: +2.00 C",
            "not solved, no such mesh",
            "worth up to 0.25 C in the answer",
            "the run did not measure what it is worth",
        ] {
            assert!(text.contains(says), "`{says}` is not in {text}");
        }
        let json = JsonValue::parse(&out(OutputMode::Json)).unwrap();
        assert_eq!(json.str_field("run"), Some("1"));
        let short = json.get("short_file").unwrap();
        let sink = short.get("heatsink").unwrap();
        assert_eq!(sink.str_field("outcome"), Some("satisfied"));
        assert_eq!(sink.f64_field("known_half_width_k"), Some(0.26));
        assert_eq!(sink.f64_field("required_margin_k"), Some(5.0));
        let assumed = short.get("assumed").and_then(JsonValue::as_array).unwrap();
        assert_eq!(assumed.len(), full.assumed.len());
        for row in assumed {
            for key in ["what", "value", "source", "effect", "write"] {
                assert!(
                    row.str_field(key).is_some_and(|text| !text.is_empty()),
                    "{key} of {row:?}"
                );
            }
        }
    }
}
