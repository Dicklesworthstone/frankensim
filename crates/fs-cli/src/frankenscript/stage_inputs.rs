//! Program-local snapshots handed directly to the existing stage producers.
//! The shared meter covers retained input bytes, not allocator overhead or RSS.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::{
    CardPackKind, CardPackSet, CommandOutput, Diagnostic, ImportCommand, OutputMode, RawCardPack,
    RawGeometryLibrary, exit,
};

#[derive(Debug, Clone)]
pub(super) struct InputBudget {
    memory: Option<u64>,
    limit: u64,
    used: Rc<Cell<u64>>,
}

impl InputBudget {
    pub(super) fn new(memory: Option<u64>) -> Self {
        Self {
            memory,
            limit: memory.map_or(0, |n| (n / 4).min(256 * 1024 * 1024)),
            used: Rc::new(Cell::new(0)),
        }
    }

    pub(super) const fn declared_memory(&self) -> Option<u64> {
        self.memory
    }
    pub(super) fn used(&self) -> u64 {
        self.used.get()
    }
    pub(super) fn remaining(&self) -> u64 {
        self.limit - self.used()
    }

    pub(super) fn charge(&self, bytes: u64) -> Result<(), String> {
        let next = self
            .used()
            .checked_add(bytes)
            .filter(|n| *n <= self.limit)
            .ok_or_else(|| {
                format!(
                    "program input snapshots need {bytes} additional bytes; {} of {} bytes remain",
                    self.remaining(),
                    self.limit
                )
            })?;
        self.used.set(next);
        Ok(())
    }
}

fn refusal(
    path: &Path,
    mode: OutputMode,
    code: &'static str,
    message: impl Into<String>,
) -> CommandOutput {
    crate::refusal(
        mode,
        exit::REFUSED,
        &Diagnostic::new(
            "run",
            code,
            message,
            "provide readable, admitted inputs within the program's declared memory allowance",
        )
        .with_subject(path.to_string_lossy().into_owned()),
        None,
    )
}

#[derive(Debug)]
pub(super) struct Snapshots {
    budget: InputBudget,
    bytes: BTreeMap<PathBuf, Rc<Vec<u8>>>,
    projects: BTreeMap<PathBuf, Rc<fs_project::DecodedProject>>,
    cards: BTreeMap<Vec<(CardPackKind, PathBuf)>, Rc<CardPackSet>>,
}

impl Snapshots {
    pub(super) fn new(budget: InputBudget) -> Self {
        Self {
            budget,
            bytes: BTreeMap::new(),
            projects: BTreeMap::new(),
            cards: BTreeMap::new(),
        }
    }

    /// Retain the first observation of a path. Check each use's byte allowance,
    /// including cache hits; a later caller cannot silently widen its limits.
    pub(super) fn bytes(
        &mut self,
        path: &Path,
        max_bytes: u64,
        mode: OutputMode,
    ) -> Result<Rc<Vec<u8>>, CommandOutput> {
        if let Some(bytes) = self.bytes.get(path) {
            if bytes.len() as u64 > max_bytes {
                return Err(refusal(
                    path,
                    mode,
                    "frankenscript-input-budget",
                    "the retained input exceeds this stage's input allowance",
                ));
            }
            return Ok(Rc::clone(bytes));
        }
        let cap = max_bytes.min(self.budget.remaining());
        let file = std::fs::File::open(path).map_err(|e| {
            refusal(
                path,
                mode,
                "frankenscript-input",
                format!("cannot open input: {e}"),
            )
        })?;
        let metadata = file.metadata().map_err(|e| {
            refusal(
                path,
                mode,
                "frankenscript-input",
                format!("cannot inspect open input: {e}"),
            )
        })?;
        if !metadata.is_file() || metadata.len() > cap {
            return Err(refusal(
                path,
                mode,
                "frankenscript-input-budget",
                format!("input must be a regular file within the remaining {cap}-byte allowance"),
            ));
        }
        let mut bytes = Vec::new();
        file.take(cap.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|e| {
                refusal(
                    path,
                    mode,
                    "frankenscript-input",
                    format!("cannot read input: {e}"),
                )
            })?;
        if bytes.len() as u64 > cap {
            return Err(refusal(
                path,
                mode,
                "frankenscript-input-budget",
                "input grew beyond its admitted byte allowance while being captured",
            ));
        }
        self.budget
            .charge(bytes.len() as u64)
            .map_err(|e| refusal(path, mode, "frankenscript-input-budget", e))?;
        let bytes = Rc::new(bytes);
        self.bytes.insert(path.to_path_buf(), Rc::clone(&bytes));
        Ok(bytes)
    }

    pub(super) fn identities(&self) -> Vec<(PathBuf, String)> {
        self.bytes
            .iter()
            .map(|(path, bytes)| (path.clone(), fs_blake3::hash_bytes(bytes).to_hex()))
            .collect()
    }

    pub(super) fn project(
        &mut self,
        path: &Path,
        mode: OutputMode,
    ) -> Result<Rc<fs_project::DecodedProject>, CommandOutput> {
        if let Some(project) = self.projects.get(path) {
            return Ok(Rc::clone(project));
        }
        let bytes = self.bytes(path, crate::MAX_PROJECT_BYTES, mode)?;
        let source = std::str::from_utf8(&bytes).map_err(|e| {
            refusal(
                path,
                mode,
                "frankenscript-project-input",
                format!("non-UTF-8 project: {e}"),
            )
        })?;
        let decoded = match path.extension().and_then(|s| s.to_str()) {
            Some("fsim") => fs_project::parse_sexpr_migrating(source).map(|p| p.decoded),
            Some("json") => fs_project::parse_json(source),
            _ => {
                return Err(refusal(
                    path,
                    mode,
                    "cli-input-format",
                    "canonical projects require a .fsim or .json extension",
                ));
            }
        }
        .map_err(|e| refusal(path, mode, e.code, e.detail))?;
        if let Some(finding) = decoded.findings().first() {
            return Err(refusal(path, mode, finding.code, finding.what.clone()));
        }
        // The decoded producer owns its canonical source as well as the raw
        // path snapshot above. Keep both retained byte strings in the meter.
        self.budget
            .charge(decoded.canonical.len() as u64)
            .map_err(|e| refusal(path, mode, "frankenscript-input-budget", e))?;
        let decoded = Rc::new(decoded);
        self.projects
            .insert(path.to_path_buf(), Rc::clone(&decoded));
        Ok(decoded)
    }

    pub(super) fn cards(
        &mut self,
        declared: &[(CardPackKind, PathBuf)],
        mode: OutputMode,
    ) -> Result<Rc<CardPackSet>, CommandOutput> {
        if let Some(cards) = self.cards.get(declared) {
            return Ok(Rc::clone(cards));
        }
        let mut raw = Vec::with_capacity(declared.len());
        let mut copies = 0_u64;
        for (kind, path) in declared {
            let cap =
                crate::MAX_CARD_PACK_BYTES.min(self.budget.remaining().saturating_sub(copies));
            let bytes = self.bytes(path, cap, mode)?;
            copies = copies.checked_add(bytes.len() as u64).ok_or_else(|| {
                refusal(
                    path,
                    mode,
                    "frankenscript-input-budget",
                    "card input byte count overflowed",
                )
            })?;
            if copies > self.budget.remaining() {
                return Err(refusal(
                    path,
                    mode,
                    "frankenscript-input-budget",
                    "retaining admitted card packs exceeds the program input allowance",
                ));
            }
            raw.push(RawCardPack {
                kind: *kind,
                source: path.to_string_lossy().into_owned(),
                bytes: bytes.as_ref().clone(),
                expect: None,
            });
        }
        let cards = CardPackSet::admit(raw)
            .map_err(|e| refusal(Path::new("card-packs"), mode, e.code, e.what))?;
        // The producer retains its own canonical pack bytes in addition to the
        // shared path snapshots. Count those bytes once per distinct pack set.
        let copies = cards.iter().map(|p| p.bytes().len() as u64).sum();
        self.budget.charge(copies).map_err(|e| {
            refusal(
                Path::new("card-packs"),
                mode,
                "frankenscript-input-budget",
                e,
            )
        })?;
        let cards = Rc::new(cards);
        self.cards.insert(declared.to_vec(), Rc::clone(&cards));
        Ok(cards)
    }

    pub(super) fn import(
        &mut self,
        command: ImportCommand,
        project: Rc<fs_project::DecodedProject>,
        mode: OutputMode,
    ) -> Result<PreparedImport, CommandOutput> {
        let mut copies = 0_u64;
        let raw = crate::prepare_import(&command, &project, mode, |path, cap| {
            let cap = (cap as u64).min(self.budget.remaining().saturating_sub(copies));
            let bytes = self.bytes(path, cap, mode)?;
            copies = copies.checked_add(bytes.len() as u64).ok_or_else(|| {
                refusal(
                    path,
                    mode,
                    "frankenscript-input-budget",
                    "geometry input byte count overflowed",
                )
            })?;
            if copies > self.budget.remaining() {
                return Err(refusal(
                    path,
                    mode,
                    "frankenscript-input-budget",
                    "retaining the import geometry exceeds the program input allowance",
                ));
            }
            Ok(bytes.as_ref().clone())
        })?;
        self.budget
            .charge(copies)
            .map_err(|e| refusal(&command.project, mode, "frankenscript-input-budget", e))?;
        Ok(PreparedImport {
            command,
            project,
            raw,
        })
    }

    pub(super) fn solve(
        &mut self,
        path: PathBuf,
        project: Rc<fs_project::DecodedProject>,
        declared: &[(CardPackKind, PathBuf)],
        mode: OutputMode,
    ) -> Result<PreparedSolve, CommandOutput> {
        Ok(PreparedSolve {
            path,
            project,
            cards: self.cards(declared, mode)?,
        })
    }
}

#[derive(Debug)]
pub(super) struct PreparedImport {
    command: ImportCommand,
    project: Rc<fs_project::DecodedProject>,
    raw: RawGeometryLibrary,
}

impl PreparedImport {
    pub(super) fn run(&self, mode: OutputMode) -> CommandOutput {
        crate::import_prepared(&self.command, &self.project, &self.raw, mode)
    }

    pub(super) fn budget_limits(&self) -> (f64, u64) {
        self.project
            .spec
            .budgets
            .as_ref()
            .map_or((0.0, 0), |b| (b.solve_time.value, b.memory_bytes))
    }
}

#[derive(Debug)]
pub(super) struct PreparedSolve {
    path: PathBuf,
    project: Rc<fs_project::DecodedProject>,
    cards: Rc<CardPackSet>,
}

impl PreparedSolve {
    pub(super) fn run(&self, ledger: &Path, workflow: bool, mode: OutputMode) -> CommandOutput {
        let (output, completed) =
            crate::solve_prepared(&self.path, ledger, &self.project, &self.cards, mode);
        if workflow {
            crate::finish_workflow(&self.path, ledger, output, completed, mode)
        } else {
            output
        }
    }

    pub(super) fn budget_limits(&self) -> (f64, u64) {
        self.project
            .spec
            .budgets
            .as_ref()
            .map_or((0.0, 0), |b| (b.solve_time.value, b.memory_bytes))
    }
}

#[cfg(test)]
#[path = "stage_inputs/tests.rs"]
mod tests;
