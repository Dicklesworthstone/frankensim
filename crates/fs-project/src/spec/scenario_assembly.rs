//! Optional `.fsim` v18 `(scenario-assembly ...)` section lowering directly to
//! `fs_scenario::Scenario` + `fs_scenario::assembly::{AssemblyInput, AssemblyDescription}`
//! + optional `fs_scenario::performance::Performance` (bead `frankensim-rc-1109-root-3gc12.11.6`).

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::{ContentHash, hash_bytes};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::{
    AssemblyDescription, AssemblyInput, ConfigurationState, DEFAULT_ASSEMBLY_BUDGET, ParameterKey,
    ParameterPath, ReferenceState, StateProvenance,
};
use fs_scenario::entity::{EntityCatalog, EntityDeclaration, EntityId, InterfacePair};
use fs_scenario::gesture::{GestureTarget, GestureValue};
use fs_scenario::performance::{
    CommandBinding, ControlChoice, DynamicControl, DynamicsRow, DynamicsTable, ImportPolicy,
    NoteChart, NoteChartEntry, Performance, SmfLimits, VelocityBin, VelocityBins, import_smf,
};
use fs_scenario::{Environment, Scenario, Violation};

use super::{EntityDecl, ProjectSpec, check_dims, dims, is_hex_digest, violation};
use crate::wire::ProjectError;

/// SI acceleration dimensions [m/s^2].
pub const ACCELERATION_DIMS: Dims = Dims([1, 0, -2, 0, 0, 0]);

const MAX_MIDI_BYTES: usize = 65_536;

/// One dimensioned parameter assignment inside a named project configuration state.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectParameterAssignment {
    /// Declared assembly entity name from `ProjectSpec::assembly`.
    pub entity: String,
    /// Stable parameter key spelling (e.g. `open_fraction`).
    pub parameter: String,
    /// Explicit finite SI value and six-base dimensions.
    pub value: QtyAny,
}

/// Named configuration state lowered into `fs_scenario::ConfigurationState`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectConfigurationState {
    /// Unique configuration state name.
    pub name: String,
    /// Explicit provenance rationale (`StateProvenance::Declared`).
    pub rationale: String,
    /// Dimensioned entity-parameter assignments.
    pub assignments: Vec<ProjectParameterAssignment>,
}

/// One MIDI note-to-configuration mapping inside [`ProjectPerformanceSection`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectNoteBinding {
    /// MIDI channel `0..=15`.
    pub channel: u8,
    /// MIDI note number `0..=127`.
    pub note: u8,
    /// Name of a declared [`ProjectConfigurationState`].
    pub configuration: String,
}

/// Optional performance attachment lowered into `fs_scenario::performance::Performance`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectPerformanceSection {
    /// Citation / source label for the note chart and velocity table.
    pub source: String,
    /// Integer control clock rate [Hz] (positive).
    pub control_rate_hz: u32,
    /// Lowercase 64-hex BLAKE3 digest of the pre-declared observation prior.
    pub observation_prior: String,
    /// Lowercase hex encoding of bounded Standard MIDI File (SMF) bytes.
    pub midi_hex: String,
    /// Explicit note-to-configuration chart entries.
    pub note_bindings: Vec<ProjectNoteBinding>,
}

/// Optional `.fsim` v18 section binding the project to a canonical `Scenario`,
/// `AssemblyInput` / frozen `AssemblyDescription` v2, and optional `Performance`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioAssemblySection {
    /// Explicit geometric reference/load state (`unloaded`, `strung`, `assembled`, `played`).
    pub reference_state: ReferenceState,
    /// Explicit world-frame gravity vector [m/s^2].
    pub gravity: [QtyAny; 3],
    /// Explicit ambient temperature [K].
    pub ambient_temperature: QtyAny,
    /// Explicit ambient pressure [Pa].
    pub ambient_pressure: QtyAny,
    /// Optional ambient relative humidity (dimensionless fraction in `[0, 1]`).
    pub relative_humidity: Option<QtyAny>,
    /// Optional named ambient fluid medium (e.g. `"air"`, `"water"`).
    pub fluid_medium: Option<String>,
    /// Named configuration states lowered into `AssemblyInput::configurations`.
    pub configurations: Vec<ProjectConfigurationState>,
    /// Optional MIDI performance bound to the lowered `AssemblyDescription` v2.
    pub performance: Option<ProjectPerformanceSection>,
}

/// Canonical `fs-scenario` objects lowered from a `.fsim` v18 [`ProjectSpec`].
#[derive(Debug, Clone)]
pub struct LoweredProjectAssembly {
    /// Canonical scenario IR model with explicit environment.
    pub scenario: Scenario,
    /// Typed assembly input bound to the project's persistent entity catalog.
    pub assembly_input: AssemblyInput,
    /// Frozen `scenario.assembly` v2 description bound to `scenario`.
    pub assembly_description: AssemblyDescription,
    /// Optional `Performance` bound to `assembly_description` when declared.
    pub performance: Option<Performance>,
}

/// Canonical lowercase slug for [`ReferenceState`].
#[must_use]
pub const fn reference_state_slug(state: ReferenceState) -> &'static str {
    match state {
        ReferenceState::Unloaded => "unloaded",
        ReferenceState::Strung => "strung",
        ReferenceState::Assembled => "assembled",
        ReferenceState::Played => "played",
    }
}

/// Parse a [`ReferenceState`] from its canonical slug.
#[must_use]
pub fn parse_reference_state(slug: &str) -> Option<ReferenceState> {
    match slug {
        "unloaded" => Some(ReferenceState::Unloaded),
        "strung" => Some(ReferenceState::Strung),
        "assembled" => Some(ReferenceState::Assembled),
        "played" => Some(ReferenceState::Played),
        _ => None,
    }
}

pub(super) fn validate_section(
    section: &ScenarioAssemblySection,
    ids: &BTreeMap<String, EntityId>,
    out: &mut Vec<Violation>,
) {
    for (i, g) in section.gravity.iter().enumerate() {
        check_dims(
            out,
            "project-scenario-assembly-dims",
            &format!("scenario-assembly.gravity[{i}]"),
            *g,
            ACCELERATION_DIMS,
        );
    }
    check_dims(
        out,
        "project-scenario-assembly-dims",
        "scenario-assembly.ambient-temperature",
        section.ambient_temperature,
        dims::TEMPERATURE,
    );
    if !(section.ambient_temperature.value.is_finite() && section.ambient_temperature.value >= 0.0)
    {
        out.push(violation(
            "project-scenario-assembly-environment",
            format!(
                "scenario-assembly ambient temperature {} K is non-finite or negative",
                section.ambient_temperature.value
            ),
            "declare a finite nonnegative absolute temperature in kelvin",
        ));
    }
    check_dims(
        out,
        "project-scenario-assembly-dims",
        "scenario-assembly.ambient-pressure",
        section.ambient_pressure,
        dims::PRESSURE,
    );
    if !(section.ambient_pressure.value.is_finite() && section.ambient_pressure.value >= 0.0) {
        out.push(violation(
            "project-scenario-assembly-environment",
            format!(
                "scenario-assembly ambient pressure {} Pa is non-finite or negative",
                section.ambient_pressure.value
            ),
            "declare a finite nonnegative absolute pressure in pascals",
        ));
    }
    if let Some(rh) = section.relative_humidity {
        check_dims(
            out,
            "project-scenario-assembly-dims",
            "scenario-assembly.relative-humidity",
            rh,
            Dims::NONE,
        );
        if !(rh.value.is_finite() && (0.0..=1.0).contains(&rh.value)) {
            out.push(violation(
                "project-scenario-assembly-environment",
                format!(
                    "scenario-assembly relative humidity {} is outside [0, 1]",
                    rh.value
                ),
                "declare a finite dimensionless relative humidity in [0, 1]",
            ));
        }
    }
    if let Some(medium) = &section.fluid_medium
        && medium.trim().is_empty()
    {
        out.push(violation(
            "project-scenario-assembly-environment",
            "scenario-assembly fluid-medium is empty",
            "name a nonempty ambient medium or omit :fluid-medium",
        ));
    }

    let mut config_names = BTreeSet::new();
    for cfg in &section.configurations {
        if cfg.name.trim().is_empty() || !config_names.insert(cfg.name.as_str()) {
            out.push(violation(
                "project-scenario-assembly-configuration",
                format!(
                    "scenario-assembly configuration `{}` is empty or duplicated",
                    cfg.name
                ),
                "give every configuration a unique nonempty name",
            ));
        }
        if cfg.rationale.trim().is_empty() {
            out.push(violation(
                "project-scenario-assembly-configuration",
                format!("configuration `{}` has an empty provenance rationale", cfg.name),
                "state an explicit provenance rationale for each declared configuration",
            ));
        }
        let mut seen_paths = BTreeSet::new();
        for assign in &cfg.assignments {
            if !ids.contains_key(&assign.entity) {
                out.push(violation(
                    "project-scenario-assembly-entity-unknown",
                    format!(
                        "configuration `{}` references undeclared entity `{}`",
                        cfg.name, assign.entity
                    ),
                    "declare the entity in `(assembly ...)` before assigning parameters to it",
                ));
            }
            if assign.parameter.trim().is_empty()
                || !assign
                    .parameter
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            {
                out.push(violation(
                    "project-scenario-assembly-parameter",
                    format!(
                        "configuration `{}` has invalid parameter key `{}`",
                        cfg.name, assign.parameter
                    ),
                    "use an ASCII identifier using [A-Za-z0-9._-]",
                ));
            }
            if !assign.value.value.is_finite() {
                out.push(violation(
                    "project-scenario-assembly-parameter",
                    format!(
                        "configuration `{}` parameter `{}` has non-finite value",
                        cfg.name, assign.parameter
                    ),
                    "supply a finite dimensioned quantity",
                ));
            }
            if !seen_paths.insert((assign.entity.as_str(), assign.parameter.as_str())) {
                out.push(violation(
                    "project-scenario-assembly-parameter",
                    format!(
                        "configuration `{}` assigns `{}.{}` more than once",
                        cfg.name, assign.entity, assign.parameter
                    ),
                    "assign each (entity, parameter) pair at most once per configuration",
                ));
            }
        }
    }

    if let Some(perf) = &section.performance {
        if perf.source.trim().is_empty() {
            out.push(violation(
                "project-scenario-assembly-performance",
                "performance source citation is empty",
                "state a nonempty source label for the performance note chart",
            ));
        }
        if perf.control_rate_hz == 0 {
            out.push(violation(
                "project-scenario-assembly-performance",
                "performance control-rate-hz must be positive",
                "declare a positive integer control sample rate in Hz",
            ));
        }
        if !is_hex_digest(&perf.observation_prior) {
            out.push(violation(
                "project-scenario-assembly-performance",
                "performance observation-prior is not a 64-character lowercase hex BLAKE3 digest",
                "supply the 64-character lowercase hex digest of the observation prior",
            ));
        }
        if perf.midi_hex.len() > 2 * MAX_MIDI_BYTES {
            out.push(violation(
                "project-scenario-assembly-performance",
                format!("performance MIDI exceeds {MAX_MIDI_BYTES} bytes"),
                "shorten the Standard MIDI File before encoding it as hexadecimal",
            ));
        } else if perf.midi_hex.is_empty()
            || !perf.midi_hex.len().is_multiple_of(2)
            || perf.midi_hex.bytes().any(|b| hex_nibble(b).is_none())
        {
            out.push(violation(
                "project-scenario-assembly-performance",
                "performance midi-hex is empty or not valid lowercase hexadecimal bytes",
                "encode bounded Standard MIDI File bytes as even-length lowercase hex",
            ));
        }
        for nb in &perf.note_bindings {
            if nb.channel > 15 || nb.note > 127 {
                out.push(violation(
                    "project-scenario-assembly-performance",
                    format!(
                        "performance note binding channel={} note={} out of MIDI bounds",
                        nb.channel, nb.note
                    ),
                    "use MIDI channel in 0..=15 and note in 0..=127",
                ));
            }
            if !config_names.contains(nb.configuration.as_str()) {
                out.push(violation(
                    "project-scenario-assembly-performance",
                    format!(
                        "performance note binding targets undeclared configuration `{}`",
                        nb.configuration
                    ),
                    "declare the configuration inside `(scenario-assembly ...)`",
                ));
            }
        }
    }
}

fn decode_hex_bytes(hex: &str) -> Option<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

fn lower_error(code: &'static str, detail: impl Into<String>, hint: &'static str) -> ProjectError {
    ProjectError {
        code,
        detail: detail.into(),
        hint: hint.to_string(),
    }
}

/// Lower a validated `.fsim` v18 project declaring `(scenario-assembly ...)` into
/// canonical `Scenario`, `AssemblyInput`, frozen `AssemblyDescription` v2, and
/// optional `Performance`.
pub(super) fn lower_project(spec: &ProjectSpec) -> Result<LoweredProjectAssembly, ProjectError> {
    let violations = spec.validate_fields();
    if !violations.is_empty() {
        return Err(lower_error(
            "fsim-assembly-lower-invalid",
            format!(
                "project has {} validation violation(s); first: {}",
                violations.len(),
                violations[0].what
            ),
            "fix all validation violations before lowering to fs-scenario",
        ));
    }
    lower_validated(spec)
}

/// Call only after `ProjectSpec::validate_fields` has resolved all references.
pub(super) fn lower_validated(spec: &ProjectSpec) -> Result<LoweredProjectAssembly, ProjectError> {
    let section = spec.scenario_assembly.as_ref().ok_or_else(|| {
        lower_error(
            "fsim-assembly-lower-missing",
            "project declares no `(scenario-assembly ...)` section",
            "add a v18 `(scenario-assembly ...)` section before lowering",
        )
    })?;
    let meta = spec
        .metadata
        .as_ref()
        .ok_or_else(|| lower_error("fsim-assembly-lower-invalid", "missing metadata", "add metadata"))?;
    let seeds = spec
        .seeds
        .as_ref()
        .ok_or_else(|| lower_error("fsim-assembly-lower-invalid", "missing seeds", "add seeds"))?;
    let decls = spec
        .assembly
        .as_ref()
        .ok_or_else(|| lower_error("fsim-assembly-lower-invalid", "missing assembly", "add assembly"))?;

    let mut env = Environment {
        gravity: section.gravity,
        ambient_temperature: section.ambient_temperature,
        ambient_pressure: section.ambient_pressure,
        relative_humidity: section.relative_humidity,
        fluid_medium: section.fluid_medium.clone(),
    };
    if let Some(rh) = section.relative_humidity {
        env = env.with_relative_humidity(rh);
    }
    let scenario = Scenario::new(&meta.name, seeds.root, env);

    let mut catalog = EntityCatalog::new();
    let mut ids: BTreeMap<String, EntityId> = BTreeMap::new();
    let mut root_id: Option<EntityId> = None;
    for decl in decls {
        let ent_decl = match decl {
            EntityDecl::Assembly { name, display, .. } => {
                EntityDeclaration::assembly(name).with_display_name(display)
            }
            EntityDecl::Part {
                parent,
                name,
                display,
                ..
            } => EntityDeclaration::part(ids[parent], name).with_display_name(display),
            EntityDecl::Region {
                parent,
                name,
                display,
                ..
            } => EntityDeclaration::region(ids[parent], name).with_display_name(display),
            EntityDecl::Surface {
                parent,
                name,
                display,
                ..
            } => EntityDeclaration::surface(ids[parent], name).with_display_name(display),
            EntityDecl::Interface {
                parent,
                name,
                from,
                to,
                display,
                ..
            } => EntityDeclaration::interface(
                ids[parent],
                name,
                InterfacePair::ordered(ids[from], ids[to]),
            )
            .with_display_name(display),
        };
        let id = catalog.declare(ent_decl).map_err(|e| {
            lower_error(
                "fsim-assembly-lower-catalog",
                e.to_string(),
                "ensure assembly entity declarations form a valid persistent catalog",
            )
        })?;
        if matches!(decl, EntityDecl::Assembly { .. }) && root_id.is_none() {
            root_id = Some(id);
        }
        ids.insert(decl.name().to_string(), id);
    }
    let root = root_id.ok_or_else(|| {
        lower_error(
            "fsim-assembly-lower-catalog",
            "assembly section declared no root assembly entity",
            "declare at least one `(assembly-decl ...)`",
        )
    })?;

    let mut configurations = Vec::with_capacity(section.configurations.len());
    let mut config_keys: BTreeSet<(EntityId, String)> = BTreeSet::new();
    for cfg in &section.configurations {
        let mut assignments = Vec::with_capacity(cfg.assignments.len());
        for a in &cfg.assignments {
            let entity = ids[&a.entity];
            let path = ParameterPath {
                entity,
                parameter: ParameterKey::new(&a.parameter, a.value.dims),
            };
            config_keys.insert((entity, a.parameter.clone()));
            assignments.push((path, a.value));
        }
        configurations.push(ConfigurationState {
            name: cfg.name.clone(),
            assignments,
            provenance: StateProvenance::Declared {
                rationale: cfg.rationale.clone(),
            },
        });
    }

    let assembly_input = AssemblyInput {
        root,
        catalog,
        parts: Vec::new(),
        interfaces: Vec::new(),
        configurations,
        observers: Vec::new(),
        reference_state: Some(section.reference_state),
    };
    let assembly_description =
        AssemblyDescription::new(&scenario, assembly_input.clone(), DEFAULT_ASSEMBLY_BUDGET)
            .map_err(|e| {
                lower_error(
                    "fsim-assembly-lower-description",
                    e.to_string(),
                    "ensure scenario-assembly satisfies frozen v2 assembly admission rules",
                )
            })?;

    let performance = if let Some(perf) = &section.performance {
        let midi = decode_hex_bytes(&perf.midi_hex).ok_or_else(|| {
            lower_error(
                "fsim-assembly-lower-performance",
                "invalid midi-hex bytes",
                "encode valid lowercase hex SMF bytes",
            )
        })?;
        let prior = ContentHash::from_hex(&perf.observation_prior).ok_or_else(|| {
            lower_error(
                "fsim-assembly-lower-performance",
                "invalid observation-prior digest",
                "provide a 64-character lowercase hex BLAKE3 digest",
            )
        })?;
        let source_hash = hash_bytes(perf.source.as_bytes());
        let cmd_name = if config_keys.contains(&(root, "player_pressure".to_string())) {
            "performance_drive"
        } else {
            "player_pressure"
        };
        let cmd_path = ParameterPath {
            entity: root,
            parameter: ParameterKey::new(cmd_name, dims::PRESSURE),
        };
        let bindings = vec![CommandBinding {
            path: cmd_path.clone(),
            track_id: cmd_name.into(),
            target: GestureTarget::BlowingPressure,
            initial: GestureValue::PressurePa(0.0),
        }];
        let controls = vec![DynamicControl {
            target: cmd_path,
            domain: (
                QtyAny::new(0.0, dims::PRESSURE),
                QtyAny::new(1.0e6, dims::PRESSURE),
            ),
            choice: ControlChoice::Fixed {
                value: QtyAny::new(2000.0, dims::PRESSURE),
                source: source_hash,
            },
        }];
        let policy = ImportPolicy {
            chart: NoteChart {
                source: source_hash,
                entries: perf
                    .note_bindings
                    .iter()
                    .map(|nb| NoteChartEntry {
                        channel: nb.channel,
                        note: nb.note,
                        configuration: nb.configuration.clone(),
                    })
                    .collect(),
            },
            velocities: VelocityBins {
                source: source_hash,
                bins: vec![VelocityBin {
                    first: 1,
                    last: 127,
                    marking: "mf".into(),
                }],
            },
            bindings,
            controllers: Vec::new(),
            control_rate_hz: perf.control_rate_hz,
            initial_tempo_us: None,
            observation_prior: prior,
        };
        let table = DynamicsTable {
            source: source_hash,
            rows: vec![DynamicsRow {
                marking: "mf".into(),
                controls,
            }],
        };
        let limits = SmfLimits {
            max_input_bytes: MAX_MIDI_BYTES,
            max_tracks: 16,
            max_events: 4_096,
            max_control_ticks: 10_000_000,
        };
        let imported = import_smf(&midi, &assembly_description, &policy, &table, limits)
            .map_err(|e| {
                lower_error(
                    "fsim-assembly-lower-performance",
                    e.to_string(),
                    "ensure SMF bytes and note chart match the declared configurations",
                )
            })?;
        Some(imported)
    } else {
        None
    };

    Ok(LoweredProjectAssembly {
        scenario,
        assembly_input,
        assembly_description,
        performance,
    })
}
