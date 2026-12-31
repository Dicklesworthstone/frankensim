//! Deterministic command-line contract for FrankenSim's Cooling 0.1 product
//! workflow.
//!
//! The v0 surface exposes `validate`, one-source `import`, `solve`, `run`,
//! `report`, `package`, and `compare` while keeping authority honest. Project
//! validation delegates to the strict [`fs_project`] readers. The export verbs
//! (`report`, `package`, `compare`) project retained receipts and never replay
//! physics; a CLI-shaped mock is not substituted for an integrated workflow.

mod acnet_command;
mod as_built_command;
mod assembly_run;
mod assimilate_command;
mod assimilate_joint_drift;
mod assimilate_run;
mod beside;
pub mod blind_validation;
mod bore_command;
mod calibration;
mod cards;
mod chiller_map;
mod cht_command;
mod cinematic;
mod cli_output;
mod compare;
mod csv_table;
mod discover;
mod electrothermal_command;
mod explain_card;
mod export_cmd;
mod fan_map;
mod frankenscript;
pub mod frustum_parity;
mod heat_deck;
mod help;
mod import;
mod json_read;
mod kept_run;
pub mod kitchen_appliance;
mod kitchen_burner_emissions;
pub mod kitchen_capex_demand;
pub mod kitchen_cfd_tables;
pub mod kitchen_checkup;
pub mod kitchen_cold;
pub mod kitchen_coldwatch;
pub mod kitchen_cook_yield;
pub mod kitchen_cooling;
pub mod kitchen_delivery;
pub mod kitchen_electrical;
pub mod kitchen_exemplar_runner;
mod kitchen_file;
pub mod kitchen_food;
pub mod kitchen_heat;
pub mod kitchen_motion;
pub mod kitchen_ops;
mod kitchen_opt_command;
pub mod kitchen_porous3d;
mod kitchen_recipe;
pub mod kitchen_run;
mod kitchen_run_cli;
pub mod kitchen_rush;
pub mod kitchen_service;
pub mod kitchen_spatial;
pub mod kitchen_uq;
pub mod kitchen_uq_command;
pub mod kitchen_vent;
pub mod kitchen_wave4_portability;
pub mod kitchen_whatif;
mod layers_command;
mod ledger_audit;
mod live;
mod machine_bearing;
mod material_command;
mod material_state_input;
mod modes_command;
mod moist_air;
mod network_answer;
mod network_command;
mod open_file;
mod package;
mod part_command;
pub mod partition_ledger;
pub mod preflight_budget;
pub mod preflight_cli;
mod pv_array;
mod recompute_fork;
mod report;
mod rs205;
mod run_answer;
mod short_form;
mod solve;
mod sound_command;
mod stage_driver;
mod static_deck;
mod step_part;
#[cfg(feature = "structure")]
mod structure_run;
mod study;
mod surrogate_command;
mod surrogate_govern;
mod surrogate_standing;
mod system_command;
mod system_ledger;
mod uq_command;
pub mod version_info;
mod voi_settle;
pub mod vv_harvest;
mod what_would_change;
pub mod workflow_fsim_lowering;
mod workflow_ledger;

use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};

pub use assembly_run::{
    ASSEMBLY_DRIVER_VERSION, ASSEMBLY_RUN_IDENTITY_DOMAIN, AssemblyAnalysisMode,
    AssemblyCancelPlan, AssemblyExplanation, AssemblyStage, explain_assembly_run, resume_assembly,
    run_assembly,
};
pub use cards::{
    AdmittedCardPack, CARD_PACK_SET_DOMAIN, CardPackKind, CardPackRefusal, CardPackSet,
    CardPackSetBuilder, MAX_CARD_PACK_BYTES, MAX_CARD_PACK_SOURCE_BYTES, MAX_CARD_PACKS,
    RawCardPack,
};
pub use cinematic::{
    CINEMATIC_CLI_CONFIG_SCHEMA, CINEMATIC_CLI_DIAGNOSTIC_SCHEMA, CINEMATIC_CLI_RESULT_SCHEMA,
    MAX_CINEMATIC_ASSET_BYTES, MAX_CINEMATIC_CONFIG_BYTES, MAX_CINEMATIC_TOTAL_ASSET_BYTES,
    MAX_CINEMATIC_TRAJECTORY_BYTES, run_cinematic_with_gate,
};
pub use discover::discover_paths;
pub use import::{
    GeometryImportLimits, GeometryImportRefusal, GeometryImportRun, RawGeometryLibrary,
    RecordedImportRefusal, RetainedGeometryImport, import_project_geometry,
};
pub use preflight_cli::{render_actionable_refusal, run_help_schema, run_preflight_check};
pub use solve::{
    CompletedStage, MAX_SOLVE_VISIBLE_OP_IDS, SOLVE_DRIVER_VERSION, SOLVE_RUN_IDENTITY_DOMAIN,
    SolveCancellationPlan, SolveDriverState, SolveEvidencePhase, SolveOutcome, SolveRefusal,
    SolveRunId, SolveRunStatus, SolveStage, StageSummary, resume_solve,
    resume_solve_with_cancellation_plan, run_solve, run_solve_with_cancellation_plan,
};
pub use study::seismic_frame;
pub use system_command::{SystemScene, SystemSceneError};
pub use system_ledger::SYSTEM_RUN_RECEIPT_SCHEMA;
pub use workflow_ledger::{COOLING_CHT_RUN_RECEIPT_SCHEMA, KITCHEN_RUN_RECEIPT_SCHEMA};

pub use cli_output::{CommandOutput, MAX_PROJECT_BYTES, exit};
use cli_output::{
    DIAGNOSTIC_SCHEMA, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, format_diagnostic,
    format_result, push_json_string, refusal,
};

const VALIDATION_AUTHORITY: &str = "structural-project-admission";
const VALIDATION_NO_CLAIM: &str =
    "does not prove artifact existence, capability availability, solvability, or physical validity";
const USAGE: &str = "frankensim [--json] --version | -V | --help-schema [<module>] | preflight [--memory-bytes <N> | --memory-mib <N>] [--threads <N>] [--wall-s <N>] | validate <project.fsim|project.json> | discover <request.json> [<pack>...] | import <project> <source>... <ledger.db> --unit <unit> (--max-hole-edges <n> | --step-root <id> --target-h <spacing>) | solve <project> <ledger.db> [--materials <pack>]... [--interfaces <pack>]... [--until-decided] [--within <time>] [--memory <size>] [--force-reuse <stage>]... [--force-slack-reuse] [--what-would-change [--free <input>[=<low>..<high>]]...] | solve --resume <run-id> <ledger.db> | report <run-id> [<ledger.db>] | package <run-id> [<ledger.db>] [--coverage <standard>] | mesh export <promoted-mesh-hash> <ledger.db> --format glb|3mf|vtk --out <path> | table export <solution-hash> <ledger.db> --format csv|arrow --out <path> | run <project|assembly> <ledger.db> [--materials <pack>]... [--interfaces <pack>]... [--analysis transient|stationary|modal|harmonic] [--until-decided] [--within <time>] [--memory <size>] [--force-reuse <stage>]... [--force-slack-reuse] [--what-would-change [--free <input>[=<low>..<high>]]...] | run --resume <run-id> <ledger.db> | run <program.fs|program.fs.json> <ledger.db> | explain <run-id> [<ledger.db>] | lineage <artifact-hash> <ledger.db> [--depth <N>] | replay-audit <a.db> <b.db> [--branch-a <b1>] [--branch-b <b2>] | fork <run-id> [<ledger.db>] --set <name>=<value>... [--materials <pack>]... [--interfaces <pack>]... [--branch <name>] [--force-reuse <stage>]... [--force-slack-reuse] | compare <left-run> <right-run> [<ledger.db>] | study <study.fsim|study.json> <ledger.db> [--budget <N>] [--multifidelity-prune [--audit-prune]] | study --resume <study-run-id> <ledger.db> [--budget <N>] | cinematic <mode> <config.fscine> <trajectory-source> [cinematic options] (verify/mux require --trajectory <artifact>; other cinematic modes also allow --run-reduced)";

const COUPLED_USAGE: &str = "Experimental coupled workflows:\n  system <scene.json>\n  acnet <network.json>\n  extremum <request.json>\n  cooling-cht <scene.json|scene.fsim> [--ledger <ledger.db>] [--emit-fsim <out.fsim>]\n  electrothermal <scene.json> [--transient <time.json>]\n  electrothermal <stack.json> --layers\n  cooling-network <request.json>\n  cooling-network resistance-design <model.json> <design.json>\n  cooling-network-uq <base-request.json> <uq-request.json> [options]\n  cooling-component-design <base-request.json> <allocation.json>\nUse each command's --help for its file-driven interface. cooling-cht and kitchen-run accept --ledger <ledger.db> to record durable fs-ledger provenance and seal format-9 EvidencePackages checkable by fs-checker, plus --emit-fsim <out.fsim> and direct `.fsim` input via lossless BLAKE3-verified S-expression lowering; system runs a device described as data on the composition kernel and reports its energy ledger. Embedded UQ and component design require an explicit CommandContext cooling worker.\n";

const PROGRAM_USAGE: &str = "FrankenScript programs:\n  plan <program.fs|program.fs.json>\n  run <program.fs|program.fs.json> <ledger.db> [--steps N] [--resume program-<hash>]\nPlanning checks every executable binding and input without opening a ledger. --steps limits newly executed stages; --resume reuses the committed prefix under the same program, input and build identities.\n";

/// Host resources needed by commands that isolate numerical evaluations in
/// child processes. Ordinary project and single-solve commands need none.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommandContext<'a> {
    /// Absolute path to a trusted `frankensim` executable for cooling UQ and
    /// component-allocation workers. The same file is launched and hashed for
    /// checkpoint identity; the caller must keep it unchanged during the run.
    /// A library call never assumes that its host executable is FrankenSim.
    pub cooling_worker: Option<&'a Path>,
}

#[derive(Debug, Clone, PartialEq)]
enum Command {
    Help,
    HelpAll,
    HelpRun,
    HelpOf(String),
    HelpSchema(Option<String>),
    Preflight(Vec<OsString>),
    Version,
    CoolingCht(Vec<OsString>),
    Acnet(Vec<OsString>),
    Extremum(Vec<OsString>),
    ChillerMap(Vec<OsString>),
    Layers(Vec<OsString>),
    Modes(Vec<OsString>),
    AsBuilt(Vec<OsString>),
    Part(Vec<OsString>),
    HeatDeck(Vec<OsString>),
    StaticDeck(Vec<OsString>),
    FrequencyDeck(Vec<OsString>),
    Sound(Vec<OsString>),
    Bore(Vec<OsString>),
    FanMap(Vec<OsString>),
    MoistAir(Vec<OsString>),
    PvArray(Vec<OsString>),
    MachineBearing(Vec<OsString>),
    Electrothermal(Vec<OsString>),
    CoolingNetwork(Vec<OsString>),
    CoolingNetworkUq(Vec<OsString>),
    CoolingComponentDesign(Vec<OsString>),
    StructureRun(Vec<OsString>),
    System(Vec<OsString>),
    Assimilate(Vec<OsString>),
    FrustumParity(Vec<OsString>),
    KitchenCapex(Vec<OsString>),
    KitchenCheckup(Vec<OsString>),
    KitchenColdwatch(Vec<OsString>),
    KitchenDelivery(Vec<OsString>),
    KitchenExemplars(Vec<OsString>),
    KitchenMotion(Vec<OsString>),
    KitchenRun(Vec<OsString>),
    KitchenRush(Vec<OsString>),
    KitchenService(Vec<OsString>),
    KitchenUq(Vec<OsString>),
    KitchenWhatif(Vec<OsString>),
    KitchenOpt(Vec<OsString>),
    KitchenSpatial(Vec<OsString>),
    KitchenWave4(Vec<OsString>),
    Surrogate(Vec<OsString>),
    Cinematic(Vec<String>),
    VvHarvest(Vec<String>),
    VvScorecard(Vec<String>),
    Validate(PathBuf),
    /// Write an example of a short file.
    New {
        kind: String,
        file: PathBuf,
    },
    PlanProgram(PathBuf),
    Program {
        program: PathBuf,
        ledger: PathBuf,
        options: frankenscript::ProgramOptions,
    },
    Discover {
        request: PathBuf,
        packs: Vec<PathBuf>,
    },
    Material(Vec<String>),
    Import(ImportCommand),
    SolveProject {
        project: PathBuf,
        ledger: PathBuf,
        /// Declared card packs in caller order. Admission canonicalizes the
        /// set, so this order does not reach the run or the stage receipt.
        cards: Vec<(CardPackKind, PathBuf)>,
        settle: voi_settle::SettleOptions,
        recompute: recompute_fork::RecomputeOptions,
        change: Option<what_would_change::Options>,
    },
    Resume {
        run_id: String,
        ledger: PathBuf,
    },
    Report {
        run_id: String,
        ledger: Option<PathBuf>,
    },
    Package {
        run_id: String,
        ledger: Option<PathBuf>,
        coverage: Option<fs_package::Standard>,
    },
    Lineage {
        artifact: String,
        ledger: PathBuf,
        depth: usize,
    },
    ReplayAudit {
        left: PathBuf,
        right: PathBuf,
        branch_a: Option<String>,
        branch_b: Option<String>,
    },
    MeshExport {
        artifact: String,
        ledger: PathBuf,
        format: export_cmd::MeshExportFormat,
        out: PathBuf,
    },
    TableExport {
        artifact: String,
        ledger: PathBuf,
        format: export_cmd::TableExportFormat,
        out: PathBuf,
    },
    Run {
        project: PathBuf,
        ledger: PathBuf,
        cards: Vec<(CardPackKind, PathBuf)>,
        analysis: Option<AssemblyAnalysisMode>,
        ldfi_cutsets: bool,
        shrink_counterexample: bool,
        settle: voi_settle::SettleOptions,
        recompute: recompute_fork::RecomputeOptions,
        change: Option<what_would_change::Options>,
    },
    RunResume {
        run_id: String,
        ledger: PathBuf,
    },
    Explain {
        run_id: String,
        ledger: Option<PathBuf>,
    },
    ForkHelp,
    Fork {
        run_id: String,
        ledger: Option<PathBuf>,
        overrides: Vec<(String, String)>,
        cards: Vec<(CardPackKind, PathBuf)>,
        branch: Option<String>,
        recompute: recompute_fork::RecomputeOptions,
    },
    MergeOmitted,
    Compare {
        left: String,
        right: String,
        ledger: Option<PathBuf>,
    },
    Study {
        study: PathBuf,
        ledger: PathBuf,
        budget: Option<String>,
        multifidelity_prune: bool,
        audit_prune: bool,
        symmetry_quotient: Option<usize>,
    },
    StudyResume {
        run: String,
        ledger: PathBuf,
        budget: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct ImportCommand {
    project: PathBuf,
    /// One raw source per project geometry row, in declaration order.
    sources: Vec<PathBuf>,
    ledger: PathBuf,
    unit: String,
    policy: ImportPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ImportPolicy {
    Mesh { max_hole_edges: usize },
    FacetedStep { root_id: u64, target_h: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjectSyntax {
    Sexpr,
    Json,
}

/// Run the CLI from UTF-8 arguments excluding the executable name.
#[must_use]
pub fn run(args: impl IntoIterator<Item = String>) -> CommandOutput {
    run_with_context(args, CommandContext::default())
}

/// Run the canonical command surface with explicit host resources.
/// UQ and component allocation require `context.cooling_worker`; their help
/// and argument admission remain available without launching a worker.
#[must_use]
pub fn run_with_context(
    args: impl IntoIterator<Item = String>,
    context: CommandContext<'_>,
) -> CommandOutput {
    run_os_with_context(args.into_iter().map(OsString::from), context)
}

fn dispatch(command: Command, mode: OutputMode, context: CommandContext<'_>) -> CommandOutput {
    match command {
        Command::Help => help(mode),
        Command::HelpAll => help_page("help all", help::all(), mode),
        Command::HelpRun => help_page("run", help::RUN.to_owned(), mode),
        Command::HelpOf(verb) => help_page(&verb, help::of(&verb).unwrap_or_else(help::all), mode),
        Command::HelpSchema(module) => {
            preflight_cli::run_help_schema(module.as_deref(), mode == OutputMode::Json)
        }
        Command::Preflight(arguments) => {
            preflight_cli::run_preflight_command(&arguments, mode == OutputMode::Json)
        }
        Command::Version => version_info::run(mode == OutputMode::Json),
        Command::CoolingCht(arguments) => cht_command::run(&arguments, mode == OutputMode::Json),
        Command::Acnet(arguments) => {
            workflow_ledger::drive_physics_verb("acnet", &arguments, mode, |fwd| {
                acnet_command::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::Extremum(arguments) => {
            workflow_ledger::drive_physics_verb("extremum", &arguments, mode, |fwd| {
                acnet_command::extremum::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::ChillerMap(arguments) => {
            workflow_ledger::drive_physics_verb("chiller-map", &arguments, mode, |fwd| {
                chiller_map::run(fwd, mode)
            })
        }
        Command::Layers(arguments) => {
            workflow_ledger::drive_physics_verb("layers", &arguments, mode, |fwd| {
                layers_command::run(fwd, mode)
            })
        }
        Command::Modes(arguments) => {
            workflow_ledger::drive_measurement("modes", &arguments, mode, modes_command::run)
        }
        Command::AsBuilt(arguments) => {
            workflow_ledger::drive_measurement("as-built", &arguments, mode, as_built_command::run)
        }
        Command::Part(arguments) => part_command::run(&arguments, mode),
        Command::HeatDeck(arguments) => {
            workflow_ledger::drive_measurement("heat-deck", &arguments, mode, heat_deck::run)
        }
        Command::StaticDeck(arguments) => {
            workflow_ledger::drive_measurement("static-deck", &arguments, mode, static_deck::run)
        }
        Command::FrequencyDeck(arguments) => workflow_ledger::drive_measurement(
            "frequency-deck",
            &arguments,
            mode,
            static_deck::frequency::run,
        ),
        Command::Sound(arguments) => {
            workflow_ledger::drive_measurement("sound", &arguments, mode, sound_command::run)
        }
        Command::Bore(arguments) => {
            workflow_ledger::drive_measurement("bore", &arguments, mode, bore_command::run)
        }
        Command::FanMap(arguments) => {
            workflow_ledger::drive_physics_verb("fan-map", &arguments, mode, |fwd| {
                fan_map::run(fwd, mode)
            })
        }
        Command::MoistAir(arguments) => {
            workflow_ledger::drive_physics_verb("moist-air", &arguments, mode, |fwd| {
                moist_air::run(fwd, mode)
            })
        }
        Command::PvArray(arguments) => {
            workflow_ledger::drive_physics_verb("pv-array", &arguments, mode, |fwd| {
                pv_array::run(fwd, mode)
            })
        }
        Command::MachineBearing(arguments) => {
            workflow_ledger::drive_physics_verb("machine-bearing", &arguments, mode, |fwd| {
                machine_bearing::run(fwd, mode)
            })
        }
        Command::Electrothermal(arguments) => {
            workflow_ledger::drive_physics_verb("electrothermal", &arguments, mode, |fwd| {
                electrothermal_command::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::CoolingNetwork(arguments) => network_answer::shown(
            mode,
            workflow_ledger::drive_physics_verb("cooling-network", &arguments, mode, |fwd| {
                network_command::run(fwd, mode == OutputMode::Json)
            }),
        ),
        Command::StructureRun(arguments) => {
            workflow_ledger::drive_physics_verb("structure-run", &arguments, mode, |fwd| {
                #[cfg(feature = "structure")]
                {
                    structure_run::run(fwd, mode, context.cooling_worker)
                }
                #[cfg(not(feature = "structure"))]
                {
                    let _ = fwd;
                    refusal(
                        mode,
                        exit::UNAVAILABLE,
                        &Diagnostic::new(
                            "structure-run",
                            "cli-structure-feature-disabled",
                            "this binary was built without the `structure` feature",
                            "rebuild `fs-cli` with `--features structure` to run three-dimensional frame analyses",
                        ),
                        None,
                    )
                }
            })
        }
        Command::System(arguments) => {
            workflow_ledger::drive_physics_verb("system", &arguments, mode, |fwd| {
                system_command::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::Assimilate(arguments) => {
            workflow_ledger::drive_physics_verb("assimilate", &arguments, mode, |fwd| {
                assimilate_command::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::FrustumParity(arguments) => {
            workflow_ledger::drive_physics_verb("frustum-parity", &arguments, mode, |fwd| {
                frustum_parity::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenCapex(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-capex", &arguments, mode, |fwd| {
                kitchen_capex_demand::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenCheckup(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-checkup", &arguments, mode, |fwd| {
                kitchen_checkup::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenDelivery(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-delivery", &arguments, mode, |fwd| {
                kitchen_delivery::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenColdwatch(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-coldwatch", &arguments, mode, |fwd| {
                kitchen_coldwatch::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenRun(arguments) => {
            kitchen_run_cli::run(&arguments, mode == OutputMode::Json)
        }
        Command::KitchenRush(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-rush", &arguments, mode, |fwd| {
                kitchen_rush::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenService(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-service", &arguments, mode, |fwd| {
                kitchen_service::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenUq(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-uq", &arguments, mode, |fwd| {
                kitchen_uq_command::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenWhatif(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-whatif", &arguments, mode, |fwd| {
                kitchen_whatif::run_beside(
                    fwd,
                    mode == OutputMode::Json,
                    Some(material_command::lookup_food),
                    live::Live::on_stderr,
                )
            })
        }
        Command::KitchenExemplars(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-exemplars", &arguments, mode, |fwd| {
                kitchen_exemplar_runner::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenMotion(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-motion", &arguments, mode, |fwd| {
                kitchen_motion::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenOpt(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-opt", &arguments, mode, |fwd| {
                kitchen_opt_command::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenSpatial(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-spatial", &arguments, mode, |fwd| {
                kitchen_spatial::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::KitchenWave4(arguments) => {
            workflow_ledger::drive_physics_verb("kitchen-wave4", &arguments, mode, |fwd| {
                kitchen_wave4_portability::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::VvHarvest(arguments) => vv_harvest::run_vv_harvest_command(&arguments, mode),
        Command::VvScorecard(arguments) => {
            explain_card::run_vv_scorecard_command(&arguments, None, mode)
        }
        Command::Surrogate(arguments) => {
            workflow_ledger::drive_physics_verb("surrogate", &arguments, mode, |fwd| {
                surrogate_command::run(fwd, mode == OutputMode::Json)
            })
        }
        Command::CoolingNetworkUq(arguments) => network_answer::shown(
            mode,
            workflow_ledger::drive_physics_verb("cooling-network-uq", &arguments, mode, |fwd| {
                uq_command::run(fwd, mode == OutputMode::Json, context.cooling_worker)
            }),
        ),
        Command::CoolingComponentDesign(arguments) => network_answer::shown(
            mode,
            workflow_ledger::drive_physics_verb(
                "cooling-component-design",
                &arguments,
                mode,
                |fwd| {
                    uq_command::component_design::run(
                        fwd,
                        mode == OutputMode::Json,
                        context.cooling_worker,
                    )
                },
            ),
        ),
        Command::Cinematic(arguments) => {
            let os_args: Vec<OsString> = arguments.into_iter().map(OsString::from).collect();
            workflow_ledger::drive_physics_verb("cinematic", &os_args, mode, |fwd| {
                let strs: Vec<String> = fwd
                    .iter()
                    .map(|s| s.to_string_lossy().into_owned())
                    .collect();
                cinematic::run(strs, mode == OutputMode::Json)
            })
        }
        Command::Validate(path) => {
            open_file::validate(&path, mode).unwrap_or_else(|| validate_path(&path, mode))
        }
        Command::New { kind, file } => short_form::new_file(&kind, &file, mode),
        Command::PlanProgram(path) => frankenscript::plan_program_path(&path, mode),
        Command::Program {
            program,
            ledger,
            options,
        } => frankenscript::run_program_options(&program, &ledger, mode, &options),
        Command::Material(words) => material_command::run(&words, mode),
        Command::Discover { request, packs } => {
            // Resolve the same inputs for the ledger and the material store.
            let (query, packs) = match discover::inputs(&request, packs) {
                Ok(inputs) => inputs,
                Err(error) => return discover::failure(mode, error),
            };
            workflow_ledger::drive_discover_verb(&request, &packs, mode, || {
                let mut registry = fs_material::graph::LawRegistry::new();
                fs_material::graph::register_standard_laws(&mut registry);
                discover::report(&query, &packs, mode, &registry)
            })
        }
        Command::Import(command) => import_path(&command, mode),
        Command::SolveProject {
            project,
            ledger,
            cards,
            settle,
            recompute,
            change,
        } => {
            let out = solve_path_with_settle_and_recompute(
                &project, &ledger, &cards, settle, recompute, mode,
            );
            what_would_change::append("solve", out, change.as_ref(), &ledger, &cards, mode)
        }
        Command::Resume { run_id, ledger } => resume_path(&run_id, &ledger, mode),
        Command::Report { run_id, ledger } => report::report_path(&run_id, ledger.as_deref(), mode),
        Command::Package {
            run_id,
            ledger,
            coverage,
        } => package::package_path(&run_id, ledger.as_deref(), coverage, mode),
        Command::Lineage {
            artifact,
            ledger,
            depth,
        } => ledger_audit::lineage_path(&artifact, &ledger, depth, mode),
        Command::ReplayAudit {
            left,
            right,
            branch_a,
            branch_b,
        } => ledger_audit::replay_audit_path(
            &left,
            &right,
            branch_a.as_deref(),
            branch_b.as_deref(),
            mode,
        ),
        Command::MeshExport {
            artifact,
            ledger,
            format,
            out,
        } => export_cmd::mesh_export_path(&artifact, &ledger, format, &out, mode),
        Command::TableExport {
            artifact,
            ledger,
            format,
            out,
        } => export_cmd::table_export_path(&artifact, &ledger, format, &out, mode),
        Command::Run {
            project,
            ledger,
            cards,
            analysis,
            ldfi_cutsets,
            shrink_counterexample,
            settle,
            recompute,
            change,
        } => {
            if change.is_some()
                && let Err(refused) = what_would_change::covers(&project, mode)
            {
                return refused;
            }
            let out = dispatch_run(
                &project,
                &ledger,
                &cards,
                analysis,
                ldfi_cutsets,
                shrink_counterexample,
                settle,
                recompute,
                mode,
            );
            what_would_change::append("run", out, change.as_ref(), &ledger, &cards, mode)
        }
        Command::RunResume { run_id, ledger } => {
            assembly_run::cli::resume_assembly_path(&run_id, &ledger, mode)
        }
        Command::Explain { run_id, ledger } => {
            kept_run::explain_path(&run_id, ledger.as_deref(), None, mode).unwrap_or_else(|| {
                assembly_run::cli::explain_assembly_path(&run_id, ledger.as_deref(), mode)
            })
        }
        Command::ForkHelp => help_page("fork", recompute_fork::FORK_HELP.to_string(), mode),
        Command::Fork {
            run_id,
            ledger,
            overrides,
            cards,
            branch,
            recompute,
        } => recompute_fork::fork_run_path(
            &run_id,
            ledger.as_deref(),
            &overrides,
            &cards,
            branch.as_deref(),
            recompute,
            mode,
        ),
        Command::MergeOmitted => recompute_fork::merge_omitted_refusal(mode),
        Command::Compare {
            left,
            right,
            ledger,
        } => compare::compare_path(&left, &right, ledger.as_deref(), mode),
        Command::Study {
            study,
            ledger,
            budget,
            multifidelity_prune,
            audit_prune,
            symmetry_quotient,
        } => {
            let mut out = study::study_path_with_prune(
                &study,
                &ledger,
                budget.as_deref(),
                study::assembly::PruneOptions {
                    enabled: multifidelity_prune,
                    audit: audit_prune,
                },
                mode,
            );
            if let Some(k_fold) = symmetry_quotient
                && out.exit_code == exit::SUCCESS
            {
                let sym_json =
                    run_live_symmetry_quotient_on_study(&ledger, &out.stdout, mode, k_fold);
                match mode {
                    OutputMode::Text => {
                        let _ = writeln!(out.stdout, "symmetry_quotient={sym_json}");
                    }
                    OutputMode::Json => {
                        inject_json_field(&mut out.stdout, "symmetry_quotient", &sym_json);
                    }
                }
            }
            out
        }
        Command::StudyResume {
            run,
            ledger,
            budget,
        } => study::resume_path(&run, &ledger, budget.as_deref(), mode),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_run(
    project: &Path,
    ledger: &Path,
    cards: &[(CardPackKind, PathBuf)],
    analysis: Option<AssemblyAnalysisMode>,
    ldfi_cutsets: bool,
    shrink_counterexample: bool,
    settle: voi_settle::SettleOptions,
    recompute: recompute_fork::RecomputeOptions,
    mode: OutputMode,
) -> CommandOutput {
    let explicit_policy = settle != voi_settle::SettleOptions::default()
        || recompute != recompute_fork::RecomputeOptions::default();
    if frankenscript::is_program(project) {
        if cards.is_empty() && analysis.is_none() && !explicit_policy {
            return frankenscript::run_program_path(project, ledger, mode);
        }
        let diagnostic = Diagnostic::new(
            "run",
            "cli-run-program-cards",
            "a FrankenScript program declares its card packs, budgets, and analysis options itself",
            "use program clauses for inputs and budgets. Apply settlement and forced reuse to individual assemblies or cooling projects",
        );
        return refusal(mode, exit::USAGE, &diagnostic, None);
    }
    if let Some(bytes) = assembly_run::cli::read_run_assembly(project, mode) {
        let mut out = assembly_run::cli::run_assembly_bytes_with_options(
            project,
            &bytes,
            ledger,
            cards,
            analysis.unwrap_or(AssemblyAnalysisMode::Transient),
            settle,
            recompute,
            mode,
        );
        if shrink_counterexample
            && out.exit_code != exit::SUCCESS
            && let Ok(src) = std::str::from_utf8(&bytes)
        {
            let loaded_packs: Vec<Vec<u8>> = cards
                .iter()
                .filter_map(|(_, p)| std::fs::read(p).ok())
                .collect();
            let slices: Vec<&[u8]> = loaded_packs.iter().map(Vec::as_slice).collect();
            let catalog = fs_fsim::PackCatalog::from_raw_bytes(&slices)
                .unwrap_or_else(|_| fs_fsim::PackCatalog::from_parts(Vec::new(), Vec::new()));
            let shrink = assembly_run::ldfi_hdd::shrink_fsim_counterexample(
                src,
                assembly_run::ldfi_hdd::MAX_HDD_REDUCTIONS,
                |cand| {
                    fs_fsim::admit_assembly_source(cand.as_bytes(), &catalog)
                        .err()
                        .map(|r| r.code.to_string())
                },
            );
            if let Ok(rep) = shrink {
                let rep_json = rep.to_json();
                match mode {
                    OutputMode::Text => {
                        let _ = writeln!(out.stderr, "hdd_shrink={rep_json}");
                    }
                    OutputMode::Json => {
                        inject_json_field(&mut out.stderr, "hdd_shrink", &rep_json);
                    }
                }
            }
        }
        if ldfi_cutsets && out.exit_code == exit::SUCCESS {
            let run_id = extract_run_id_from_output(&out.stdout, mode);
            let ldfi_json = run_id
                .as_deref()
                .and_then(|rid| {
                    assembly_run::ldfi_hdd::analyze_assembly_run_ldfi_cutsets(ledger, rid)
                })
                .map_or_else(|| "null".to_owned(), |rep| rep.to_json());
            match mode {
                OutputMode::Text => {
                    let _ = writeln!(
                        out.stdout,
                        "ldfi_cutsets_status=ready_max_k_{}",
                        assembly_run::ldfi_hdd::MAX_LDFI_CARDINALITY
                    );
                    let _ = writeln!(out.stdout, "ldfi_cutsets={ldfi_json}");
                }
                OutputMode::Json => {
                    inject_json_field(&mut out.stdout, "ldfi_cutsets", &ldfi_json);
                }
            }
        }
        return out;
    }
    if system_ledger::looks_like_scene(project) {
        if explicit_policy {
            let diagnostic = Diagnostic::new(
                "run",
                "cli-run-system-options",
                "the scene driver cannot honor settlement, budget overrides or forced stage reuse",
                "declare the scene budget in the input and omit the unsupported flags",
            );
            return refusal(mode, exit::USAGE, &diagnostic, None);
        }
        if !cards.is_empty() {
            let diagnostic = Diagnostic::new(
                "run",
                "cli-run-system-cards",
                "a composition-kernel scene declares its material packs itself",
                "declare card packs in the scene's `materials` object instead of CLI flags",
            );
            return refusal(mode, exit::USAGE, &diagnostic, None);
        }
        if analysis.is_some() {
            let diagnostic = Diagnostic::new(
                "run",
                "cli-run-analysis-scene",
                "`--analysis` applies to canonical `(assembly …)` files, not composition-kernel scenes",
                "omit `--analysis` for scenes or pass a canonical `(assembly …)` file",
            );
            return refusal(mode, exit::USAGE, &diagnostic, None);
        }
        return system_ledger::run_scene_path(project, ledger, mode);
    }
    if analysis.is_some() {
        let diagnostic = Diagnostic::new(
            "run",
            "cli-run-analysis-project",
            "`--analysis` applies to canonical `(assembly …)` files, not cooling `(project …)` files",
            "omit `--analysis` for cooling projects or pass a canonical `(assembly …)` file",
        );
        return refusal(mode, exit::USAGE, &diagnostic, None);
    }
    run_workflow_path_with_settle_and_recompute(project, ledger, cards, settle, recompute, mode)
}

/// Splice a single key/raw-JSON-value pair into the top-level JSON object in `doc`.
fn inject_json_field(doc: &mut String, key: &str, raw_json_value: &str) {
    let trimmed_end = doc.trim_end();
    if let Some(close_idx) = trimmed_end.rfind('}') {
        let mut insertion = String::with_capacity(key.len() + raw_json_value.len() + 6);
        insertion.push(',');
        push_json_string(&mut insertion, key);
        insertion.push(':');
        insertion.push_str(raw_json_value);
        doc.insert_str(close_idx, &insertion);
    }
}

fn extract_run_id_from_output(stdout: &str, mode: OutputMode) -> Option<String> {
    match mode {
        OutputMode::Json => json_read::JsonValue::parse(stdout)
            .ok()
            .and_then(|v| v.str_field("run").map(str::to_owned)),
        OutputMode::Text => stdout
            .lines()
            .find_map(|line| line.strip_prefix("run=").map(str::to_owned)),
    }
}

/// Load retained `study-iterations` `(candidates, values_by_id, study_id)` for a
/// ledgered `study-<hash>` receipt pointer.
fn load_retained_study_iterates(
    ledger_path: &Path,
    run_ptr: &str,
) -> Option<(
    Vec<study::assembly::galois_symmetry::DesignCandidate>,
    std::collections::BTreeMap<usize, f64>,
    Option<fs_blake3::ContentHash>,
)> {
    use study::assembly::galois_symmetry::DesignCandidate;
    let rec_hex = run_ptr.strip_prefix("study-")?;
    let rec_hash = fs_blake3::ContentHash::from_hex(rec_hex)?;
    let lp = ledger_path.to_str()?;
    let ledger = fs_ledger::Ledger::open(lp).ok()?;
    let rec_bytes = ledger.get_artifact_bounded(&rec_hash, 16 * 1024 * 1024).ok()??;
    let rec_str = std::str::from_utf8(&rec_bytes).ok()?;
    let rec_val = json_read::JsonValue::parse(rec_str).ok()?;
    let sid = rec_val
        .str_field("study_id")
        .and_then(fs_blake3::ContentHash::from_hex);
    let iter_hash = rec_val
        .str_field("iterations")
        .and_then(fs_blake3::ContentHash::from_hex)?;
    let iter_bytes = ledger.get_artifact_bounded(&iter_hash, 16 * 1024 * 1024).ok()??;
    let iter_str = std::str::from_utf8(&iter_bytes).ok()?;
    let iter_val = json_read::JsonValue::parse(iter_str).ok()?;
    let rows = iter_val
        .get("iterations")
        .and_then(json_read::JsonValue::as_array)?;

    let mut candidates = Vec::new();
    let mut values_by_id = std::collections::BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        let id = row
            .f64_field("iter")
            .map(|v| v as usize)
            .unwrap_or(idx + 1);
        let xs = row
            .get("x")
            .and_then(json_read::JsonValue::as_array)
            .map(|a| {
                let x0 = a.first().and_then(json_read::JsonValue::as_f64).unwrap_or(0.0);
                let x1 = a.get(1).and_then(json_read::JsonValue::as_f64).unwrap_or(0.0);
                [x0, x1]
            })
            .unwrap_or([0.0, 0.0]);
        let obj = row
            .f64_field("scalar_objective")
            .or_else(|| row.f64_field("raw_objective_qoi"))
            .unwrap_or(0.0);
        if obj.is_finite() {
            candidates.push(DesignCandidate {
                id,
                params: xs,
                coarse_cost: 1.0,
                fine_cost: 20.0,
            });
            values_by_id.insert(id, obj);
        }
    }
    Some((candidates, values_by_id, sid))
}

/// Audit cyclic/dihedral `k_fold` equivariance across a completed study.
///
/// Honest fail-closed boundary: a generic study file does not declare a
/// physical cyclic-symmetric linear operator. Applying a hardcoded 1-D
/// circulant stencil to unrelated scalar study iterates would fabricate a
/// symmetry quotient, so we refuse fail-closed with the retained iterate count.
fn run_live_symmetry_quotient_on_study(
    ledger_path: &Path,
    stdout: &str,
    mode: OutputMode,
    k_fold: usize,
) -> String {
    let rhs: Vec<f64> = extract_run_id_from_output(stdout, mode)
        .and_then(|run_ptr| load_retained_study_iterates(ledger_path, &run_ptr))
        .map(|(cands, vals, _)| {
            cands
                .iter()
                .filter_map(|c| vals.get(&c.id).copied())
                .filter(|v| v.is_finite())
                .collect()
        })
        .unwrap_or_default();

    let n = rhs.len();
    if n < k_fold || k_fold < 2 || !n.is_multiple_of(k_fold) {
        return format!(
            "{{\"schema\":\"frankensim.symmetry.quotient.v1\",\"status\":\"refused_dimension\",\"k_fold\":{k_fold},\"solution_len\":{n}}}"
        );
    }

    format!(
        "{{\"schema\":\"frankensim.symmetry.quotient.v1\",\"status\":\"refused_undeclared_cyclic_operator\",\"k_fold\":{k_fold},\"solution_len\":{n},\"reason\":\"study declares no cyclic-symmetric system operator; refusing to apply a synthetic 1-D circulant stencil to unrelated scalar iterates\"}}"
    )
}

/// Run the CLI from platform arguments excluding the executable name.
/// File-driven coupled commands retain native path operands. Commands with a
/// UTF-8 grammar return a structured encoding refusal for non-UTF-8 arguments.
#[must_use]
pub fn run_os(args: impl IntoIterator<Item = OsString>) -> CommandOutput {
    run_os_with_context(args, CommandContext::default())
}

/// Platform-argument counterpart of [`run_with_context`], retaining the path
/// and encoding semantics of [`run_os`].
#[must_use]
pub fn run_os_with_context(
    args: impl IntoIterator<Item = OsString>,
    context: CommandContext<'_>,
) -> CommandOutput {
    let raw_args: Vec<OsString> = args.into_iter().collect();
    let (explain_level, cleaned_args) = match explain_card::strip_explain_level_flag(raw_args) {
        Ok(pair) => pair,
        Err(diagnostic) => return refusal(OutputMode::Text, exit::USAGE, &diagnostic, None),
    };
    let mode = if cleaned_args.iter().any(|word| word == "--json") {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let (cleaned_args, short) = match short_form::open(cleaned_args, mode) {
        Ok(opened) => opened,
        Err(out) => return out,
    };
    let opened = match open_file::open(cleaned_args) {
        Ok(opened) => opened,
        Err(diagnostic) => return refusal(mode, exit::INPUT, &diagnostic, None),
    };
    match parse_args(opened.args.clone()) {
        Ok((mode, command)) => {
            if let Some(first) = &opened.first {
                let out = run_os_with_context(first.clone(), context);
                if out.exit_code != exit::SUCCESS {
                    return out;
                }
            }
            let Some(level) = explain_level else {
                let layer_text = mode == OutputMode::Text && matches!(&command, Command::Layers(_));
                let kept = match (short, &command) {
                    (Some(short), Command::Run { ledger, cards, .. }) => {
                        Some((short, ledger.clone(), cards.clone()))
                    }
                    (Some(short), Command::Study { ledger, .. }) => {
                        Some((short, ledger.clone(), Vec::new()))
                    }
                    (Some(short), Command::KitchenRun(args) | Command::Layers(args)) => {
                        short_form::kitchen_ledger(args).map(|ledger| (short, ledger, Vec::new()))
                    }
                    _ => None,
                };
                let out = opened.annotate(dispatch(command, mode, context), mode);
                return match kept {
                    Some((short, ledger, cards)) => short.finish(out, &ledger, &cards, mode),
                    None if layer_text && out.exit_code == exit::SUCCESS => {
                        short_form::display_layers(out)
                    }
                    None => out,
                };
            };
            let out = match command {
                Command::Explain { run_id, ledger } => {
                    kept_run::explain_path(&run_id, ledger.as_deref(), Some(level), mode)
                        .unwrap_or_else(|| {
                            explain_card::render_explain_decision_card(
                                &run_id,
                                ledger.as_deref(),
                                level,
                                mode,
                            )
                        })
                }
                Command::VvScorecard(arguments) => {
                    explain_card::run_vv_scorecard_command(&arguments, Some(level), mode)
                }
                other => {
                    let (verb, subject, ledger_hint) = describe_command_for_card(&other);
                    let input_mode = match &other {
                        Command::Modes(_)
                        | Command::AsBuilt(_)
                        | Command::HeatDeck(_)
                        | Command::StaticDeck(_)
                        | Command::FrequencyDeck(_)
                        | Command::Sound(_)
                        | Command::Bore(_)
                        | Command::Layers(_) => OutputMode::Json,
                        _ => mode,
                    };
                    let out = dispatch(other, input_mode, context);
                    explain_card::wrap_command_output_as_decision_card(
                        verb,
                        &subject,
                        ledger_hint.as_deref(),
                        out,
                        level,
                        mode,
                    )
                }
            };
            opened.annotate(out, mode)
        }
        Err((mode, mut diagnostic)) => {
            // A wrong option of one command needs that command's lines, not the whole grammar.
            if diagnostic.fix == USAGE
                && let Some(page) = help::of(diagnostic.command)
            {
                diagnostic.fix = page.trim_end().to_owned();
            }
            let class = resource_cap_exit_class(&diagnostic.code).unwrap_or(exit::USAGE);
            refusal(mode, class, &diagnostic, None)
        }
    }
}

fn describe_command_for_card(cmd: &Command) -> (&'static str, String, Option<String>) {
    let extract_ledger_os = |args: &[OsString]| -> Option<String> {
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--ledger"
                && let Some(next) = args.get(i + 1)
            {
                return Some(next.to_string_lossy().into_owned());
            }
            if let Some(s) = args[i].to_str()
                && let Some(val) = s.strip_prefix("--ledger=")
            {
                return Some(val.to_string());
            }
            i += 1;
        }
        None
    };
    match cmd {
        Command::Run {
            project, ledger, ..
        } => (
            "run",
            project.to_string_lossy().into_owned(),
            Some(ledger.to_string_lossy().into_owned()),
        ),
        Command::Program {
            program, ledger, ..
        } => (
            "run",
            program.to_string_lossy().into_owned(),
            Some(ledger.to_string_lossy().into_owned()),
        ),
        Command::SolveProject {
            project, ledger, ..
        } => (
            "solve",
            project.to_string_lossy().into_owned(),
            Some(ledger.to_string_lossy().into_owned()),
        ),
        Command::Study { study, ledger, .. } => (
            "study",
            study.to_string_lossy().into_owned(),
            Some(ledger.to_string_lossy().into_owned()),
        ),
        Command::StudyResume { run, ledger, .. } => (
            "study",
            run.clone(),
            Some(ledger.to_string_lossy().into_owned()),
        ),
        Command::CoolingCht(args) => (
            "cooling-cht",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "cooling-cht".into()),
            extract_ledger_os(args),
        ),
        Command::Layers(args) => (
            "layers",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "layers".into()),
            extract_ledger_os(args),
        ),
        Command::Modes(args) => (
            "modes",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "modes".into()),
            extract_ledger_os(args),
        ),
        Command::AsBuilt(args) => (
            "as-built",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "as-built".into()),
            extract_ledger_os(args),
        ),
        Command::Part(args) => (
            "part",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "part".into()),
            None,
        ),
        Command::HeatDeck(args) => (
            "heat-deck",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "heat-deck".into()),
            extract_ledger_os(args),
        ),
        Command::StaticDeck(args) => (
            "static-deck",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "static-deck".into()),
            extract_ledger_os(args),
        ),
        Command::FrequencyDeck(args) => (
            "frequency-deck",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "frequency-deck".into()),
            extract_ledger_os(args),
        ),
        Command::Sound(args) => (
            "sound",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "sound".into()),
            extract_ledger_os(args),
        ),
        Command::Bore(args) => (
            "bore",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "bore".into()),
            extract_ledger_os(args),
        ),
        Command::KitchenRun(args) => (
            "kitchen-run",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "kitchen-run".into()),
            extract_ledger_os(args),
        ),
        Command::System(args) => (
            "system",
            args.first()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "system".into()),
            extract_ledger_os(args),
        ),
        Command::VvHarvest(args) => (
            "vv-harvest",
            args.first().cloned().unwrap_or_else(|| "vv-harvest".into()),
            None,
        ),
        _ => ("frankensim", "cli-command".into(), None),
    }
}

/// Validate already-loaded project bytes. This is the pure validation seam
/// used by conformance tests and embedders that own their own bounded I/O.
#[must_use]
pub fn validate_source(
    project: &str,
    source: &str,
    json_input: bool,
    json_output: bool,
) -> CommandOutput {
    let syntax = if json_input {
        ProjectSyntax::Json
    } else {
        ProjectSyntax::Sexpr
    };
    let mode = if json_output {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    validate_loaded(project, source, syntax, mode)
}

/// The single exit class each card-pack resource-cap code maps to, no matter
/// which layer catches it (bead p63op). These invocations MATCH the
/// documented grammar (`[--materials <pack>]...` is unbounded repetition) and
/// are refused by a resource ceiling, which is exactly the case the
/// `exit::INPUT` doc names; reporting USAGE or REFUSED depending on the
/// catching layer made (code, class) ambiguous for callers.
fn resource_cap_exit_class(code: &str) -> Option<u8> {
    matches!(
        code,
        "cli-solve-card-pack-count" | "cli-solve-card-pack-size"
    )
    .then_some(exit::INPUT)
}

fn parse_args(
    args: impl IntoIterator<Item = OsString>,
) -> Result<(OutputMode, Command), (OutputMode, Diagnostic)> {
    let mut mode = OutputMode::Text;
    let mut saw_json = false;
    let mut positional = Vec::new();
    for argument in args {
        if argument == "--json" {
            if saw_json {
                return Err((
                    OutputMode::Json,
                    Diagnostic::new(
                        "arguments",
                        "cli-duplicate-flag",
                        "`--json` was provided more than once",
                        "provide `--json` at most once",
                    ),
                ));
            }
            saw_json = true;
            mode = OutputMode::Json;
        } else {
            positional.push(argument);
        }
    }

    // `help <command>` is `<command> --help`.
    if positional.len() == 2
        && positional[0] == "help"
        && positional[1]
            .to_str()
            .is_some_and(|verb| help::of(verb).is_some())
    {
        positional.swap(0, 1);
        positional[1] = "--help".into();
    }

    // Preserve opaque path operands for the workflows that already accept
    // them; only the project/IR grammar below requires UTF-8 strings.
    let native = match positional.as_slice() {
        // These have no page of their own.
        [verb, flag]
            if flag == "--help"
                && matches!(
                    verb.to_str(),
                    Some(
                        "structure-run"
                            | "vv-harvest"
                            | "vv-scorecard"
                            | "layers"
                            | "modes"
                            | "as-built"
                            | "part"
                            | "heat-deck"
                            | "static-deck"
                            | "frequency-deck"
                            | "sound"
                            | "bore"
                    )
                ) =>
        {
            Some(Command::HelpOf(verb.to_string_lossy().into_owned()))
        }
        [verb, rest @ ..] if verb == "preflight" => Some(Command::Preflight(rest.to_vec())),
        [verb, rest @ ..] if verb == "cooling-cht" => Some(Command::CoolingCht(rest.to_vec())),
        [verb, rest @ ..] if verb == "acnet" => Some(Command::Acnet(rest.to_vec())),
        [verb, rest @ ..] if verb == "extremum" => Some(Command::Extremum(rest.to_vec())),
        [verb, rest @ ..] if verb == "chiller-map" => Some(Command::ChillerMap(rest.to_vec())),
        [verb, rest @ ..] if verb == "layers" => Some(Command::Layers(rest.to_vec())),
        [verb, rest @ ..] if verb == "modes" => Some(Command::Modes(rest.to_vec())),
        [verb, rest @ ..] if verb == "as-built" => Some(Command::AsBuilt(rest.to_vec())),
        [verb, rest @ ..] if verb == "part" => Some(Command::Part(rest.to_vec())),
        [verb, rest @ ..] if verb == "heat-deck" => Some(Command::HeatDeck(rest.to_vec())),
        [verb, rest @ ..] if verb == "static-deck" => Some(Command::StaticDeck(rest.to_vec())),
        [verb, rest @ ..] if verb == "frequency-deck" => {
            Some(Command::FrequencyDeck(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "sound" => Some(Command::Sound(rest.to_vec())),
        [verb, rest @ ..] if verb == "bore" => Some(Command::Bore(rest.to_vec())),
        [verb, rest @ ..] if verb == "fan-map" => Some(Command::FanMap(rest.to_vec())),
        [verb, rest @ ..] if verb == "moist-air" => Some(Command::MoistAir(rest.to_vec())),
        [verb, rest @ ..] if verb == "pv-array" => Some(Command::PvArray(rest.to_vec())),
        [verb, rest @ ..] if verb == "machine-bearing" => {
            Some(Command::MachineBearing(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "electrothermal" => {
            Some(Command::Electrothermal(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "cooling-network" => {
            Some(Command::CoolingNetwork(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "cooling-network-uq" => {
            Some(Command::CoolingNetworkUq(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "cooling-component-design" => {
            Some(Command::CoolingComponentDesign(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "structure-run" => Some(Command::StructureRun(rest.to_vec())),
        [verb, rest @ ..] if verb == "system" => Some(Command::System(rest.to_vec())),
        [verb, rest @ ..] if verb == "assimilate" => Some(Command::Assimilate(rest.to_vec())),
        [verb, rest @ ..] if verb == "frustum-parity" => {
            Some(Command::FrustumParity(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-capex" => Some(Command::KitchenCapex(rest.to_vec())),
        [verb, rest @ ..] if verb == "kitchen-checkup" => {
            Some(Command::KitchenCheckup(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-delivery" => {
            Some(Command::KitchenDelivery(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-coldwatch" => {
            Some(Command::KitchenColdwatch(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-run" => Some(Command::KitchenRun(rest.to_vec())),
        [verb, rest @ ..] if verb == "kitchen-rush" => Some(Command::KitchenRush(rest.to_vec())),
        [verb, rest @ ..] if verb == "kitchen-service" => {
            Some(Command::KitchenService(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-uq" => Some(Command::KitchenUq(rest.to_vec())),
        [verb, rest @ ..] if verb == "kitchen-whatif" => {
            Some(Command::KitchenWhatif(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-exemplars" => {
            Some(Command::KitchenExemplars(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-motion" => {
            Some(Command::KitchenMotion(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-opt" => Some(Command::KitchenOpt(rest.to_vec())),
        [verb, rest @ ..] if verb == "kitchen-spatial" => {
            Some(Command::KitchenSpatial(rest.to_vec()))
        }
        [verb, rest @ ..] if verb == "kitchen-wave4" => Some(Command::KitchenWave4(rest.to_vec())),
        [verb, rest @ ..] if verb == "surrogate" => Some(Command::Surrogate(rest.to_vec())),
        _ => None,
    };
    if let Some(command) = native {
        return Ok((mode, command));
    }
    let positional = positional
        .into_iter()
        .map(|argument| {
            argument.into_string().map_err(|_| {
                (
                    mode,
                    Diagnostic::new(
                        "arguments",
                        "cli-argument-encoding",
                        "an argument is not valid UTF-8",
                        "pass UTF-8 command names, paths, and run identifiers for this command",
                    ),
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let command = match positional.as_slice() {
        [flag] if flag == "--help" || flag == "help" => Command::Help,
        [verb, all] if verb == "help" && all == "all" => Command::HelpAll,
        [verb, flag] if verb == "run" && flag == "--help" => Command::HelpRun,
        [flag] if flag == "--help-schema" => Command::HelpSchema(None),
        [flag, module] if flag == "--help-schema" && is_operand(module) => {
            Command::HelpSchema(Some(module.clone()))
        }
        [flag] if flag == "--version" || flag == "-V" => Command::Version,
        [verb, rest @ ..] if verb == "cinematic" => Command::Cinematic(rest.to_vec()),
        [verb, rest @ ..] if verb == "vv-harvest" => Command::VvHarvest(rest.to_vec()),
        [verb, rest @ ..] if verb == "vv-scorecard" => Command::VvScorecard(rest.to_vec()),
        [verb, rest @ ..] if verb == "material" => Command::Material(rest.to_vec()),
        [verb, request, packs @ ..]
            if verb == "discover"
                && is_operand(request)
                && packs.iter().all(|pack| is_operand(pack)) =>
        {
            Command::Discover {
                request: PathBuf::from(request),
                packs: packs.iter().map(PathBuf::from).collect(),
            }
        }
        [verb, project] if verb == "validate" && is_operand(project) => {
            Command::Validate(PathBuf::from(project))
        }
        [verb, _, flag] if verb == "new" && flag == "--help" => {
            Command::HelpOf(verb.clone())
        }
        [verb, kind, file] if verb == "new" && is_operand(kind) && is_operand(file) => {
            Command::New {
                kind: kind.clone(),
                file: PathBuf::from(file),
            }
        }
        [verb, program]
            if verb == "plan"
                && is_operand(program)
                && frankenscript::is_program(Path::new(program)) =>
        {
            Command::PlanProgram(PathBuf::from(program))
        }
        [verb, rest @ ..] if verb == "import" && rest != ["--help"] => {
            Command::Import(parse_import_args(rest).map_err(|diagnostic| (mode, diagnostic))?)
        }
        [verb, resume, run_id, ledger]
            if verb == "solve"
                && resume == "--resume"
                && is_operand(run_id)
                && is_operand(ledger) =>
        {
            Command::Resume {
                run_id: run_id.clone(),
                ledger: PathBuf::from(ledger),
            }
        }
        [verb, project, ledger, rest @ ..]
            if verb == "solve" && is_operand(project) && is_operand(ledger) =>
        {
            let (rest, change) = what_would_change::take_options("solve", rest)
                .map_err(|diagnostic| (mode, diagnostic))?;
            let (cards, settle, recompute) =
                parse_solve_args(&rest).map_err(|diagnostic| (mode, diagnostic))?;
            Command::SolveProject {
                project: PathBuf::from(project),
                ledger: PathBuf::from(ledger),
                cards,
                settle,
                recompute,
                change,
            }
        }
        [verb, run_id] if verb == "report" && is_operand(run_id) => Command::Report {
            run_id: run_id.clone(),
            ledger: None,
        },
        [verb, run_id, ledger] if verb == "report" && is_operand(run_id) && is_operand(ledger) => {
            Command::Report {
                run_id: run_id.clone(),
                ledger: Some(PathBuf::from(ledger)),
            }
        }
        [verb, run_id, rest @ ..] if verb == "package" && is_operand(run_id) => {
            let (ledger, coverage) =
                package::parse_package_args(rest).map_err(|diagnostic| (mode, diagnostic))?;
            Command::Package {
                run_id: run_id.clone(),
                ledger,
                coverage,
            }
        }
        [verb, artifact, ledger, rest @ ..]
            if verb == "lineage" && is_operand(artifact) && is_operand(ledger) =>
        {
            let depth =
                ledger_audit::parse_lineage_args(rest).map_err(|diagnostic| (mode, *diagnostic))?;
            Command::Lineage {
                artifact: artifact.clone(),
                ledger: PathBuf::from(ledger),
                depth,
            }
        }
        [verb, left, right, rest @ ..]
            if verb == "replay-audit" && is_operand(left) && is_operand(right) =>
        {
            let (branch_a, branch_b) = ledger_audit::parse_replay_audit_args(rest)
                .map_err(|diagnostic| (mode, *diagnostic))?;
            Command::ReplayAudit {
                left: PathBuf::from(left),
                right: PathBuf::from(right),
                branch_a,
                branch_b,
            }
        }
        [verb, sub, artifact, ledger, rest @ ..]
            if verb == "mesh" && sub == "export" && is_operand(artifact) && is_operand(ledger) =>
        {
            let (format, out) = export_cmd::parse_mesh_export_args(rest)
                .map_err(|diagnostic| (mode, *diagnostic))?;
            Command::MeshExport {
                artifact: artifact.clone(),
                ledger: PathBuf::from(ledger),
                format,
                out,
            }
        }
        [verb, sub, artifact, ledger, rest @ ..]
            if verb == "table" && sub == "export" && is_operand(artifact) && is_operand(ledger) =>
        {
            let (format, out) = export_cmd::parse_table_export_args(rest)
                .map_err(|diagnostic| (mode, *diagnostic))?;
            Command::TableExport {
                artifact: artifact.clone(),
                ledger: PathBuf::from(ledger),
                format,
                out,
            }
        }
        [verb, flag, run_id, ledger]
            if verb == "run" && flag == "--resume" && is_operand(run_id) && is_operand(ledger) =>
        {
            Command::RunResume {
                run_id: run_id.clone(),
                ledger: PathBuf::from(ledger),
            }
        }
        [verb, program, ledger, rest @ ..]
            if verb == "run"
                && is_operand(program)
                && is_operand(ledger)
                && frankenscript::is_program(Path::new(program))
                && !rest.is_empty()
                && rest
                    .iter()
                    .any(|arg| matches!(arg.as_str(), "--steps" | "--resume")) =>
        {
            Command::Program {
                program: PathBuf::from(program),
                ledger: PathBuf::from(ledger),
                options: frankenscript::parse_options(rest)
                    .map_err(|diagnostic| (mode, diagnostic))?,
            }
        }
        [verb, project, ledger, rest @ ..]
            if verb == "run" && is_operand(project) && is_operand(ledger) =>
        {
            let (rest, change) = what_would_change::take_options("run", rest)
                .map_err(|diagnostic| (mode, diagnostic))?;
            let (cards, analysis, ldfi_cutsets, shrink_counterexample, settle, recompute) =
                parse_run_args(&rest).map_err(|diagnostic| (mode, diagnostic))?;
            Command::Run {
                project: PathBuf::from(project),
                ledger: PathBuf::from(ledger),
                cards,
                analysis,
                ldfi_cutsets,
                shrink_counterexample,
                settle,
                recompute,
                change,
            }
        }
        [verb] if verb == "fork" => Command::ForkHelp,
        [verb, flag] if verb == "fork" && matches!(flag.as_str(), "--help" | "-h" | "help") => {
            Command::ForkHelp
        }
        [verb, run_id, rest @ ..] if verb == "fork" && is_operand(run_id) => {
            parse_fork_args(run_id, rest).map_err(|diagnostic| (mode, diagnostic))?
        }
        [verb, ..] if verb == "merge" => Command::MergeOmitted,
        [verb, run_id] if verb == "explain" && is_operand(run_id) => Command::Explain {
            run_id: run_id.clone(),
            ledger: None,
        },
        [verb, run_id, ledger] if verb == "explain" && is_operand(run_id) && is_operand(ledger) => {
            Command::Explain {
                run_id: run_id.clone(),
                ledger: Some(PathBuf::from(ledger)),
            }
        }
        [verb, left, right] if verb == "compare" && is_operand(left) && is_operand(right) => {
            Command::Compare {
                left: left.clone(),
                right: right.clone(),
                ledger: None,
            }
        }
        [verb, left, right, ledger]
            if verb == "compare" && is_operand(left) && is_operand(right) && is_operand(ledger) =>
        {
            Command::Compare {
                left: left.clone(),
                right: right.clone(),
                ledger: Some(PathBuf::from(ledger)),
            }
        }
        [verb, flag, run, ledger, rest @ ..]
            if verb == "study" && flag == "--resume" && is_operand(run) && is_operand(ledger) =>
        {
            let flags =
                parse_study_budget_args(rest).map_err(|diagnostic| (mode, diagnostic))?;
            Command::StudyResume {
                run: run.clone(),
                ledger: PathBuf::from(ledger),
                budget: flags.budget,
            }
        }
        [verb, study, ledger, rest @ ..]
            if verb == "study" && is_operand(study) && is_operand(ledger) =>
        {
            let flags =
                parse_study_budget_args(rest).map_err(|diagnostic| (mode, diagnostic))?;
            Command::Study {
                study: PathBuf::from(study),
                ledger: PathBuf::from(ledger),
                budget: flags.budget,
                multifidelity_prune: flags.multifidelity_prune,
                audit_prune: flags.audit_prune,
                symmetry_quotient: flags.symmetry_quotient,
            }
        }
        [verb, flag] if flag == "--help" && help::of(verb).is_some() => {
            Command::HelpOf(verb.clone())
        }
        _ => {
            let (message, fix) = help::mistaken(&positional);
            return Err((
                mode,
                Diagnostic::new("arguments", "cli-usage", message, fix),
            ));
        }
    };
    Ok((mode, command))
}

struct StudyFlags {
    budget: Option<String>,
    multifidelity_prune: bool,
    audit_prune: bool,
    symmetry_quotient: Option<usize>,
}

fn parse_study_budget_args(args: &[String]) -> Result<StudyFlags, Diagnostic> {
    let mut budget = None;
    let mut multifidelity_prune = false;
    let mut audit_prune = false;
    let mut symmetry_quotient = None;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--budget" => {
                if budget.is_some() {
                    return Err(Diagnostic::new(
                        "study",
                        "cli-study-usage",
                        "`--budget` may be provided at most once",
                        USAGE,
                    ));
                }
                let Some(value) = args.get(idx + 1) else {
                    return Err(Diagnostic::new(
                        "study",
                        "cli-study-usage",
                        "study requires one study file, one ledger, and optional `--budget <N>`",
                        USAGE,
                    ));
                };
                if !is_operand(value) {
                    return Err(Diagnostic::new(
                        "study",
                        "cli-study-argument",
                        format!("`--budget` requires a positive integer value; got `{value}`"),
                        USAGE,
                    ));
                }
                budget = Some(value.clone());
                idx += 2;
            }
            "--multifidelity-prune" => {
                multifidelity_prune = true;
                idx += 1;
            }
            "--audit-prune" | "--audit" => {
                audit_prune = true;
                idx += 1;
            }
            "--symmetry-quotient" => {
                if symmetry_quotient.is_some() {
                    return Err(Diagnostic::new(
                        "study",
                        "cli-study-usage",
                        "`--symmetry-quotient` may be provided at most once",
                        USAGE,
                    ));
                }
                let Some(value) = args.get(idx + 1) else {
                    return Err(Diagnostic::new(
                        "study",
                        "cli-study-usage",
                        "`--symmetry-quotient` requires an integer sector fold `k >= 2`",
                        USAGE,
                    ));
                };
                let parsed = value.parse::<usize>().ok().filter(|&k| k >= 2);
                let Some(k_fold) = parsed else {
                    return Err(Diagnostic::new(
                        "study",
                        "cli-study-argument",
                        format!("`--symmetry-quotient` requires an integer `k >= 2`; got `{value}`"),
                        USAGE,
                    ));
                };
                symmetry_quotient = Some(k_fold);
                idx += 2;
            }
            _ => {
                return Err(Diagnostic::new(
                    "study",
                    "cli-study-usage",
                    "study requires one study file, one ledger, and optional `--budget <N>`",
                    USAGE,
                ));
            }
        }
    }
    if audit_prune && !multifidelity_prune {
        return Err(Diagnostic::new(
            "study",
            "cli-study-usage",
            "`--audit-prune` requires `--multifidelity-prune`",
            USAGE,
        ));
    }
    Ok(StudyFlags {
        budget,
        multifidelity_prune,
        audit_prune,
        symmetry_quotient,
    })
}

/// Parse the solve verb's card-pack, `--until-decided`, and recompute flags.
fn parse_solve_args(
    args: &[String],
) -> Result<
    (
        Vec<(CardPackKind, PathBuf)>,
        voi_settle::SettleOptions,
        recompute_fork::RecomputeOptions,
    ),
    Diagnostic,
> {
    let mut cards = Vec::new();
    let mut settle = voi_settle::SettleOptions::default();
    let mut recompute = recompute_fork::RecomputeOptions::default();
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "--until-decided" => {
                settle.until_decided = true;
                index += 1;
                continue;
            }
            "--force-slack-reuse" => {
                recompute.force_slack_reuse = true;
                index += 1;
                continue;
            }
            "--force-reuse" | "--require-reuse" => {
                let Some(stage) = args.get(index + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "solve",
                        "cli-solve-usage",
                        "`--force-reuse` requires a stage name (e.g. conduction, flow-network)",
                        USAGE,
                    ));
                };
                recompute.force_reuse_stages.insert(stage.clone());
                index += 2;
                continue;
            }
            "--within" => {
                if settle.within_s.is_some() {
                    return Err(Diagnostic::new(
                        "solve",
                        "cli-solve-usage",
                        "`--within` may be stated at most once",
                        USAGE,
                    ));
                }
                let Some(value) = args.get(index + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "solve",
                        "cli-solve-usage",
                        "`--within` requires a duration such as 60s, 5m, or 10m",
                        USAGE,
                    ));
                };
                let secs = voi_settle::parse_duration_secs(value).map_err(|msg| {
                    Diagnostic::new("solve", "cli-solve-argument", msg, USAGE)
                })?;
                settle.within_s = Some(secs);
                index += 2;
                continue;
            }
            "--memory" => {
                if settle.memory_bytes.is_some() {
                    return Err(Diagnostic::new(
                        "solve",
                        "cli-solve-usage",
                        "`--memory` may be stated at most once",
                        USAGE,
                    ));
                }
                let Some(value) = args.get(index + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "solve",
                        "cli-solve-usage",
                        "`--memory` requires a size such as 64MiB, 256MiB, or 1GiB",
                        USAGE,
                    ));
                };
                let bytes = voi_settle::parse_memory_bytes(value).map_err(|msg| {
                    Diagnostic::new("solve", "cli-solve-argument", msg, USAGE)
                })?;
                settle.memory_bytes = Some(bytes);
                index += 2;
                continue;
            }
            "--materials" | "--interfaces" => {
                let kind = if args[index] == "--materials" {
                    CardPackKind::Material
                } else {
                    CardPackKind::Interface
                };
                let Some(value) = args.get(index + 1) else {
                    return Err(solve_usage_diagnostic());
                };
                if !is_operand(value) {
                    return Err(solve_usage_diagnostic());
                }
                if cards.len() >= MAX_CARD_PACKS {
                    return Err(Diagnostic::new(
                        "solve",
                        "cli-solve-card-pack-count",
                        format!("the invocation declares more than {MAX_CARD_PACKS} card packs"),
                        "reduce the pack set to the cards the project actually binds",
                    ));
                }
                cards.push((kind, PathBuf::from(value)));
                index += 2;
            }
            _ => return Err(solve_usage_diagnostic()),
        }
    }
    Ok((cards, settle, recompute))
}

fn solve_usage_diagnostic() -> Diagnostic {
    Diagnostic::new(
        "solve",
        "cli-solve-usage",
        "solve flags must be `--materials <pack>`, `--interfaces <pack>`, `--until-decided`, `--within <time>`, `--memory <size>`, `--force-reuse <stage>`, `--force-slack-reuse`, or `--what-would-change`",
        USAGE,
    )
}

fn run_usage_diagnostic() -> Diagnostic {
    Diagnostic::new(
        "run",
        "cli-run-usage",
        "run flags must be `--materials <pack>`, `--interfaces <pack>`, `--analysis <mode>`, `--until-decided`, `--within <time>`, `--memory <size>`, `--force-reuse <stage>`, `--force-slack-reuse`, `--ldfi-cutsets`, `--shrink-counterexample`, or `--what-would-change`",
        USAGE,
    )
}

type RunArgs = (
    Vec<(CardPackKind, PathBuf)>,
    Option<AssemblyAnalysisMode>,
    bool,
    bool,
    voi_settle::SettleOptions,
    recompute_fork::RecomputeOptions,
);

fn parse_run_args(args: &[String]) -> Result<RunArgs, Diagnostic> {
    let mut cards = Vec::new();
    let mut analysis = None;
    let mut ldfi_cutsets = false;
    let mut shrink_counterexample = false;
    let mut settle = voi_settle::SettleOptions::default();
    let mut recompute = recompute_fork::RecomputeOptions::default();
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "--ldfi-cutsets" => {
                ldfi_cutsets = true;
                index += 1;
                continue;
            }
            "--shrink-counterexample" => {
                shrink_counterexample = true;
                index += 1;
                continue;
            }
            "--until-decided" => {
                settle.until_decided = true;
                index += 1;
                continue;
            }
            "--force-slack-reuse" => {
                recompute.force_slack_reuse = true;
                index += 1;
                continue;
            }
            "--force-reuse" | "--require-reuse" => {
                let Some(stage) = args.get(index + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-run-usage",
                        "`--force-reuse` requires a stage name (e.g. conduction, run, plan)",
                        USAGE,
                    ));
                };
                recompute.force_reuse_stages.insert(stage.clone());
                index += 2;
                continue;
            }
            "--within" => {
                if settle.within_s.is_some() {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-run-usage",
                        "`--within` may be stated at most once",
                        USAGE,
                    ));
                }
                let Some(value) = args.get(index + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-run-usage",
                        "`--within` requires a duration such as 60s, 5m, or 10m",
                        USAGE,
                    ));
                };
                let secs = voi_settle::parse_duration_secs(value)
                    .map_err(|msg| Diagnostic::new("run", "cli-run-argument", msg, USAGE))?;
                settle.within_s = Some(secs);
                index += 2;
                continue;
            }
            "--memory" => {
                if settle.memory_bytes.is_some() {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-run-usage",
                        "`--memory` may be stated at most once",
                        USAGE,
                    ));
                }
                let Some(value) = args.get(index + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-run-usage",
                        "`--memory` requires a size such as 64MiB, 256MiB, or 1GiB",
                        USAGE,
                    ));
                };
                let bytes = voi_settle::parse_memory_bytes(value)
                    .map_err(|msg| Diagnostic::new("run", "cli-run-argument", msg, USAGE))?;
                settle.memory_bytes = Some(bytes);
                index += 2;
                continue;
            }
            "--materials" | "--interfaces" => {
                let kind = if args[index] == "--materials" {
                    CardPackKind::Material
                } else {
                    CardPackKind::Interface
                };
                let Some(value) = args.get(index + 1).filter(|v| is_operand(v)) else {
                    return Err(run_usage_diagnostic());
                };
                if cards.len() >= MAX_CARD_PACKS {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-solve-card-pack-count",
                        format!("the invocation declares more than {MAX_CARD_PACKS} card packs"),
                        "reduce the pack set to the cards the input actually binds",
                    ));
                }
                cards.push((kind, PathBuf::from(value)));
            }
            "--analysis" => {
                let Some(value) = args.get(index + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-run-analysis-usage",
                        "`--analysis` requires one of transient, stationary, modal, or harmonic",
                        USAGE,
                    ));
                };
                if analysis.is_some() {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-run-analysis-usage",
                        "`--analysis` may be stated at most once",
                        "pass a single `--analysis` mode",
                    ));
                }
                let Some(parsed) = AssemblyAnalysisMode::parse(value) else {
                    return Err(Diagnostic::new(
                        "run",
                        "cli-run-analysis-usage",
                        format!("unknown analysis mode `{value}`"),
                        "choose one of transient, stationary, modal, or harmonic",
                    ));
                };
                analysis = Some(parsed);
            }
            _ => return Err(run_usage_diagnostic()),
        }
        index += 2;
    }
    Ok((cards, analysis, ldfi_cutsets, shrink_counterexample, settle, recompute))
}

fn parse_fork_args(run_id: &str, args: &[String]) -> Result<Command, Diagnostic> {
    let mut ledger: Option<PathBuf> = None;
    let mut overrides = Vec::new();
    let mut cards = Vec::new();
    let mut branch = None;
    let mut recompute = recompute_fork::RecomputeOptions::default();
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--help" | "-h" => return Ok(Command::ForkHelp),
            "--set" => {
                let Some(val) = args.get(idx + 1) else {
                    return Err(Diagnostic::new(
                        "fork",
                        "cli-fork-usage",
                        "`--set` requires `<name>=<value>`",
                        recompute_fork::FORK_USAGE,
                    ));
                };
                overrides.push(recompute_fork::parse_set_override(val)?);
                idx += 2;
            }
            "--ledger" => {
                let Some(path) = args.get(idx + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "fork",
                        "cli-fork-usage",
                        "`--ledger` requires a ledger path",
                        recompute_fork::FORK_USAGE,
                    ));
                };
                if ledger.is_some() {
                    return Err(Diagnostic::new(
                        "fork",
                        "cli-fork-usage",
                        "ledger path may be stated at most once",
                        recompute_fork::FORK_USAGE,
                    ));
                }
                ledger = Some(PathBuf::from(path));
                idx += 2;
            }
            "--branch" => {
                let Some(name) = args.get(idx + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "fork",
                        "cli-fork-usage",
                        "`--branch` requires a branch name",
                        recompute_fork::FORK_USAGE,
                    ));
                };
                branch = Some(name.clone());
                idx += 2;
            }
            "--materials" | "--interfaces" => {
                let kind = if args[idx] == "--materials" {
                    CardPackKind::Material
                } else {
                    CardPackKind::Interface
                };
                let Some(path) = args.get(idx + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "fork",
                        "cli-fork-usage",
                        "`--materials`/`--interfaces` requires a card pack path",
                        recompute_fork::FORK_USAGE,
                    ));
                };
                cards.push((kind, PathBuf::from(path)));
                idx += 2;
            }
            "--force-slack-reuse" => {
                recompute.force_slack_reuse = true;
                idx += 1;
            }
            "--force-reuse" | "--require-reuse" => {
                let Some(stage) = args.get(idx + 1).filter(|v| is_operand(v)) else {
                    return Err(Diagnostic::new(
                        "fork",
                        "cli-fork-usage",
                        "`--force-reuse` requires a stage name",
                        recompute_fork::FORK_USAGE,
                    ));
                };
                recompute.force_reuse_stages.insert(stage.clone());
                idx += 2;
            }
            other if is_operand(other) && ledger.is_none() => {
                ledger = Some(PathBuf::from(other));
                idx += 1;
            }
            other => {
                return Err(Diagnostic::new(
                    "fork",
                    "cli-fork-usage",
                    format!("unexpected argument `{other}` in fork"),
                    recompute_fork::FORK_USAGE,
                ));
            }
        }
    }
    Ok(Command::Fork {
        run_id: run_id.to_string(),
        ledger,
        overrides,
        cards,
        branch,
        recompute,
    })
}

fn parse_import_args(args: &[String]) -> Result<ImportCommand, Diagnostic> {
    // `<project> <source>... <ledger.db>`: every operand before the first
    // flag; the first is the project, the last the ledger, and the ones in
    // between bind to the project's geometry rows in declaration order.
    let operands = args.iter().take_while(|arg| is_operand(arg)).count();
    if operands < 3 || args.len() < operands + 2 {
        return Err(import_usage_diagnostic());
    }
    let mut unit = None;
    let mut max_hole_edges = None;
    let mut step_root = None;
    let mut target_h = None;
    let mut index = operands;
    while index < args.len() {
        let flag = &args[index];
        let Some(value) = args.get(index + 1) else {
            return Err(import_usage_diagnostic());
        };
        match flag.as_str() {
            "--unit" if unit.is_none() && is_operand(value) => unit = Some(value.clone()),
            "--max-hole-edges" if max_hole_edges.is_none() => {
                max_hole_edges = value.parse::<usize>().ok();
                if max_hole_edges.is_none() {
                    return Err(Diagnostic::new(
                        "import",
                        "cli-import-argument",
                        format!(
                            "`--max-hole-edges` requires a non-negative integer; got `{value}`"
                        ),
                        USAGE,
                    ));
                }
            }
            "--step-root" if step_root.is_none() => {
                step_root = value.parse::<u64>().ok().filter(|root| *root > 0);
                if step_root.is_none() {
                    return Err(Diagnostic::new(
                        "import",
                        "cli-import-argument",
                        format!("`--step-root` requires a positive integer; got `{value}`"),
                        USAGE,
                    ));
                }
            }
            "--target-h" if target_h.is_none() => {
                target_h = value
                    .parse::<f64>()
                    .ok()
                    .filter(|spacing| spacing.is_finite() && *spacing > 0.0);
                if target_h.is_none() {
                    return Err(Diagnostic::new(
                        "import",
                        "cli-import-argument",
                        format!("`--target-h` requires a finite positive number; got `{value}`"),
                        USAGE,
                    ));
                }
            }
            _ => return Err(import_usage_diagnostic()),
        }
        index += 2;
    }
    let unit = unit.ok_or_else(import_usage_diagnostic)?;
    let policy = match (max_hole_edges, step_root, target_h) {
        (Some(max_hole_edges), None, None) => ImportPolicy::Mesh { max_hole_edges },
        (None, Some(root_id), Some(target_h)) => ImportPolicy::FacetedStep { root_id, target_h },
        _ => return Err(import_usage_diagnostic()),
    };
    Ok(ImportCommand {
        project: PathBuf::from(&args[0]),
        sources: args[1..operands - 1].iter().map(PathBuf::from).collect(),
        ledger: PathBuf::from(&args[operands - 1]),
        unit,
        policy,
    })
}

fn import_usage_diagnostic() -> Diagnostic {
    Diagnostic::new(
        "import",
        "cli-import-usage",
        "import requires one project, one raw source per geometry row, one ledger, one unit, and exactly one format policy",
        USAGE,
    )
}

fn is_operand(value: &str) -> bool {
    !value.is_empty() && !value.starts_with('-')
}

fn help(mode: OutputMode) -> CommandOutput {
    let usage = format!(
        "{USAGE}\n\nBranching and selective recomputation:\n  {}\n  {}\n\n{PROGRAM_USAGE}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{COUPLED_USAGE}",
        recompute_fork::FORK_USAGE,
        recompute_fork::MERGE_OMITTED_NOTE,
        layers_command::USAGE,
        modes_command::USAGE,
        as_built_command::USAGE,
        part_command::USAGE,
        heat_deck::USAGE,
        static_deck::USAGE,
        static_deck::frequency::USAGE,
        sound_command::USAGE,
        bore_command::USAGE,
        chiller_map::USAGE,
        fan_map::USAGE,
        moist_air::USAGE,
        pv_array::USAGE,
        machine_bearing::USAGE
    );
    match mode {
        OutputMode::Text => help_page("help", help::SHORT.to_owned(), mode),
        OutputMode::Json => help_page("help", format!("{usage}\n\n{}", help::all()), mode),
    }
}

fn help_page(command: &str, page: String, mode: OutputMode) -> CommandOutput {
    let stdout = match mode {
        OutputMode::Text => page,
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":");
            push_json_string(&mut out, command);
            out.push_str(",\"status\":\"ok\",\"usage\":");
            push_json_string(&mut out, &page);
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

// The import flow reads as one narrative from argument admission to ledger
// retention; the length lint is satisfied by narrative order, not splitting.
// The ledger closure's Err carries the crate's by-value refusal idiom.
#[allow(clippy::too_many_lines, clippy::result_large_err)]
fn import_path(command: &ImportCommand, mode: OutputMode) -> CommandOutput {
    let decoded = match read_project_for_import(&command.project, mode) {
        Ok(decoded) => decoded,
        Err(output) => return output,
    };
    let raw = match prepare_import(command, &decoded, mode, |path, cap| {
        read_raw_import_source(path, cap, mode, &command.project.to_string_lossy())
    }) {
        Ok(raw) => raw,
        Err(output) => return output,
    };
    import_prepared(command, &decoded, &raw, mode)
}

/// Admit an import against caller-retained project and geometry snapshots.
#[allow(clippy::too_many_lines, clippy::result_large_err)]
fn prepare_import(
    command: &ImportCommand,
    decoded: &fs_project::DecodedProject,
    mode: OutputMode,
    mut read: impl FnMut(&Path, usize) -> Result<Vec<u8>, CommandOutput>,
) -> Result<RawGeometryLibrary, CommandOutput> {
    let project_label = command.project.to_string_lossy();
    let findings = decoded.findings();
    if !findings.is_empty() {
        let mut stderr = String::new();
        for finding in &findings {
            stderr.push_str(&format_diagnostic(
                mode,
                &Diagnostic::new(
                    "import",
                    finding.code,
                    finding.what.clone(),
                    finding.fix.clone(),
                )
                .with_subject(project_label.as_ref()),
            ));
        }
        return Err(CommandOutput {
            exit_code: exit::REFUSED,
            stdout: format_result(
                mode,
                "import",
                "refused",
                &project_label,
                None,
                findings.len(),
            ),
            stderr,
        });
    }
    let Some(geometry) = decoded.spec.geometry.as_ref() else {
        return Err(import_refusal(
            mode,
            &project_label,
            "project-geometry-missing",
            "project has no geometry section",
            "declare exactly one imported geometry receipt row for this command",
        ));
    };
    if geometry.len() != command.sources.len() {
        return Err(import_refusal(
            mode,
            &project_label,
            "cli-import-source-count",
            format!(
                "the project declares {} geometry row(s) but {} source(s) were given",
                geometry.len(),
                command.sources.len()
            ),
            "pass one source per geometry row, in the project's declaration order",
        ));
    }
    if geometry.len() > 1 && matches!(command.policy, ImportPolicy::FacetedStep { .. }) {
        return Err(import_refusal(
            mode,
            &project_label,
            "cli-import-source-count",
            "a faceted-STEP import names one root entity, so it takes exactly one source",
            "import a multi-source project with mesh sources, or split it",
        ));
    }
    let declared_memory = decoded
        .spec
        .budgets
        .as_ref()
        .and_then(|budgets| usize::try_from(budgets.memory_bytes).ok())
        .unwrap_or(usize::MAX);
    let source_cap = GeometryImportLimits::DEFAULT
        .max_source_bytes
        .min(declared_memory);
    let mut sources = Vec::with_capacity(command.sources.len());
    for path in &command.sources {
        sources.push(read(path, source_cap)?);
    }

    let mut raw = RawGeometryLibrary::new();
    for ((artifact, path), source_bytes) in geometry.iter().zip(&command.sources).zip(sources) {
        match command.policy {
            ImportPolicy::Mesh { max_hole_edges } => {
                raw.insert_mesh(
                    artifact,
                    path.to_string_lossy(),
                    source_bytes,
                    command.unit.clone(),
                    max_hole_edges,
                    Vec::new(),
                );
            }
            ImportPolicy::FacetedStep { root_id, target_h } => {
                raw.insert_faceted_step(
                    artifact,
                    path.to_string_lossy(),
                    source_bytes,
                    root_id,
                    command.unit.clone(),
                    target_h,
                    Vec::new(),
                );
            }
        }
    }
    Ok(raw)
}

/// Execute the ordinary import producer without reopening any input path.
#[allow(clippy::result_large_err)]
fn import_prepared(
    command: &ImportCommand,
    decoded: &fs_project::DecodedProject,
    raw: &RawGeometryLibrary,
    mode: OutputMode,
) -> CommandOutput {
    let project_label = command.project.to_string_lossy();
    let ledger_path = match command.ledger.to_str() {
        Some(path) if !path.is_empty() => path,
        _ => {
            return import_input_refusal(
                mode,
                &project_label,
                "cli-import-ledger-path",
                "ledger path is not valid non-empty UTF-8",
                "provide a UTF-8 SQLite ledger path",
            );
        }
    };
    let ledger = match fs_ledger::Ledger::open(ledger_path) {
        Ok(ledger) => ledger,
        Err(error) => {
            return import_input_refusal(
                mode,
                &project_label,
                "cli-import-ledger-open",
                format!("cannot open import ledger `{ledger_path}`: {error}"),
                ledger_open_fix(
                    &error,
                    "provide a writable ledger path whose parent directory exists, then retry",
                ),
            );
        }
    };

    let mut limits = GeometryImportLimits::DEFAULT;
    limits.max_sources = command.sources.len();
    if let Some(budgets) = decoded.spec.budgets.as_ref() {
        let memory_bytes = usize::try_from(budgets.memory_bytes).unwrap_or(usize::MAX);
        limits.max_source_bytes = limits.max_source_bytes.min(memory_bytes);
        limits.max_total_source_bytes = limits.max_total_source_bytes.min(memory_bytes);
    }
    let seed = decoded.spec.seeds.as_ref().map_or(0, |seeds| seeds.root);
    let gate = fs_exec::CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    let result = pool.scope(|arena| {
        let cx = fs_exec::Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed,
                kernel_id: 0x66_73_63_6c_69_69_6d_70,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        import_project_geometry(&decoded.spec, raw, &ledger, limits, &cx)
    });
    match result {
        Ok(run) => format_import_success(mode, &project_label, ledger_path, &run),
        Err(error) => {
            let mut message = error.what;
            if let Some(recorded) = error.recorded {
                let _ = write!(
                    message,
                    "; refusal retained as ledger operation {} and diagnostic artifact {}",
                    recorded.op_id,
                    recorded.diagnostic_artifact.to_hex()
                );
            }
            import_refusal(mode, &project_label, error.code, message, error.fix)
        }
    }
}

fn read_project_for_import(
    path: &Path,
    mode: OutputMode,
) -> Result<fs_project::DecodedProject, CommandOutput> {
    let label = path.to_string_lossy();
    let syntax = match path.extension().and_then(|extension| extension.to_str()) {
        Some("fsim") => ProjectSyntax::Sexpr,
        Some("json") => ProjectSyntax::Json,
        _ => {
            return Err(import_input_refusal(
                mode,
                &label,
                "cli-input-format",
                format!("project `{label}` has no admitted .fsim or .json extension"),
                "name canonical s-expression projects *.fsim and canonical JSON projects *.json",
            ));
        }
    };
    let metadata = std::fs::metadata(path).map_err(|error| {
        import_input_refusal(
            mode,
            &label,
            "cli-input-read",
            format!("cannot inspect project: {error}"),
            "provide a readable regular UTF-8 project file",
        )
    })?;
    if !metadata.is_file() || metadata.len() > MAX_PROJECT_BYTES {
        return Err(import_input_refusal(
            mode,
            &label,
            "cli-input-too-large",
            format!("project must be a regular file no larger than {MAX_PROJECT_BYTES} bytes"),
            "provide a stable bounded canonical project file",
        ));
    }
    let file = std::fs::File::open(path).map_err(|error| {
        import_input_refusal(
            mode,
            &label,
            "cli-input-read",
            format!("cannot open project: {error}"),
            "provide a readable regular UTF-8 project file",
        )
    })?;
    let mut source = String::new();
    file.take(MAX_PROJECT_BYTES.saturating_add(1))
        .read_to_string(&mut source)
        .map_err(|error| {
            import_input_refusal(
                mode,
                &label,
                "cli-input-read",
                format!("cannot read UTF-8 project: {error}"),
                "provide a readable regular UTF-8 project file",
            )
        })?;
    if u64::try_from(source.len()).map_or(true, |length| length > MAX_PROJECT_BYTES) {
        return Err(import_input_refusal(
            mode,
            &label,
            "cli-input-too-large",
            format!("project exceeded the {MAX_PROJECT_BYTES}-byte cap while being read"),
            "retry against a stable file no larger than the documented cap",
        ));
    }
    let decoded = fs_project::parse_file(&source, matches!(syntax, ProjectSyntax::Json))
        .map_err(|error| import_refusal(mode, &label, error.code, error.detail, error.hint))?;
    Ok(decoded)
}

/// Bounded read of one declared card pack.
///
/// The size gate runs against the file's metadata before any read, and the
/// read itself takes one byte more than the ceiling so a file that grows
/// between the two still refuses instead of being silently truncated.
fn read_card_pack(
    kind: CardPackKind,
    path: &Path,
    mode: OutputMode,
) -> Result<Vec<u8>, CommandOutput> {
    let label = path.to_string_lossy();
    let refuse = |code: &str, message: String, fix: &str| {
        let diagnostic = Diagnostic::new("solve", code.to_string(), message, fix.to_string())
            .with_subject(label.to_string());
        refusal(mode, exit::INPUT, &diagnostic, None)
    };
    let expected = match kind {
        CardPackKind::Material => fs_matdb_store::PackKind::MaterialCard,
        CardPackKind::Interface => fs_matdb_store::PackKind::Interface,
    };
    if let Some((_, pack)) =
        material_command::by_name(path, Some(expected)).map_err(|(_, code, detail)| {
            refuse(code, detail, "supply a pack path, full card state or hash")
        })?
    {
        let bytes = pack.to_bytes();
        if bytes.len() as u64 > MAX_CARD_PACK_BYTES {
            return Err(refuse(
                "cli-solve-card-pack-size",
                format!(
                    "{} pack `{label}` exceeds {MAX_CARD_PACK_BYTES} bytes",
                    kind.label()
                ),
                "supply a card pack inside the documented ceiling",
            ));
        }
        return Ok(bytes);
    }
    let metadata = std::fs::metadata(path).map_err(|error| {
        refuse(
            "cli-solve-card-pack-read",
            format!("cannot read {} pack `{label}`: {error}", kind.label()),
            "supply a readable normalized card pack",
        )
    })?;
    if !metadata.is_file() || metadata.len() > MAX_CARD_PACK_BYTES {
        return Err(refuse(
            "cli-solve-card-pack-size",
            format!(
                "{} pack `{label}` is not a regular file within {MAX_CARD_PACK_BYTES} bytes",
                kind.label()
            ),
            "supply a regular card-pack file inside the documented ceiling",
        ));
    }
    let file = std::fs::File::open(path).map_err(|error| {
        refuse(
            "cli-solve-card-pack-read",
            format!("cannot open {} pack `{label}`: {error}", kind.label()),
            "supply a readable normalized card pack",
        )
    })?;
    let mut bytes = Vec::new();
    file.take(MAX_CARD_PACK_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            refuse(
                "cli-solve-card-pack-read",
                format!("cannot read {} pack `{label}`: {error}", kind.label()),
                "supply a readable normalized card pack",
            )
        })?;
    if bytes.len() as u64 > MAX_CARD_PACK_BYTES {
        return Err(refuse(
            "cli-solve-card-pack-size",
            format!(
                "{} pack `{label}` exceeds {MAX_CARD_PACK_BYTES} bytes",
                kind.label()
            ),
            "supply a card pack inside the documented ceiling",
        ));
    }
    Ok(bytes)
}

fn admit_card_packs(
    declared: &[(CardPackKind, PathBuf)],
    mode: OutputMode,
) -> Result<CardPackSet, CommandOutput> {
    let mut raw = Vec::with_capacity(declared.len());
    for (kind, path) in declared {
        let bytes = read_card_pack(*kind, path, mode)?;
        raw.push(RawCardPack {
            kind: *kind,
            source: path.to_string_lossy().into_owned(),
            bytes,
            expect: None,
        });
    }
    CardPackSet::admit(raw).map_err(|refused| {
        let class = resource_cap_exit_class(refused.code).unwrap_or(exit::REFUSED);
        let diagnostic =
            Diagnostic::new("solve", refused.code.to_string(), refused.what, refused.fix);
        refusal(mode, class, &diagnostic, None)
    })
}

/// Run `solve` and also return `(run id, stages completed)` when the run
/// completed every stage, so `run` can chain the export verbs on the exact
/// run the solver sealed.
fn solve_path_with_run(
    project: &Path,
    ledger_path: &Path,
    declared_cards: &[(CardPackKind, PathBuf)],
    recompute: recompute_fork::RecomputeOptions,
    mode: OutputMode,
) -> (
    CommandOutput,
    Option<(String, usize, Vec<recompute_fork::StageRecomputeRecord>)>,
) {
    let decoded = match read_project_for_solve(project, mode) {
        Ok(decoded) => decoded,
        Err(output) => return (output, None),
    };
    let cards = match admit_card_packs(declared_cards, mode) {
        Ok(cards) => cards,
        Err(output) => return (output, None),
    };
    solve_prepared_with_recompute(project, ledger_path, &decoded, &cards, recompute, mode)
}

fn solve_prepared(
    project: &Path,
    ledger_path: &Path,
    decoded: &fs_project::DecodedProject,
    cards: &CardPackSet,
    mode: OutputMode,
) -> (CommandOutput, Option<(String, usize)>) {
    let (out, completed) = solve_prepared_with_recompute(
        project,
        ledger_path,
        decoded,
        cards,
        recompute_fork::RecomputeOptions::default(),
        mode,
    );
    (out, completed.map(|(r, s, _)| (r, s)))
}

fn solve_prepared_with_recompute(
    project: &Path,
    ledger_path: &Path,
    decoded: &fs_project::DecodedProject,
    cards: &CardPackSet,
    recompute: recompute_fork::RecomputeOptions,
    mode: OutputMode,
) -> (
    CommandOutput,
    Option<(String, usize, Vec<recompute_fork::StageRecomputeRecord>)>,
) {
    let project_label = project.to_string_lossy();
    let findings = decoded.findings();
    if !findings.is_empty() {
        let mut stderr = String::new();
        for finding in &findings {
            let diagnostic = Diagnostic::new(
                "solve",
                finding.code,
                finding.what.clone(),
                finding.fix.clone(),
            )
            .with_subject(project_label.to_string());
            stderr.push_str(&format_diagnostic(mode, &diagnostic));
        }
        return (
            CommandOutput {
                exit_code: exit::REFUSED,
                stdout: format_result(
                    mode,
                    "solve",
                    "refused",
                    &project_label,
                    None,
                    findings.len(),
                ),
                stderr,
            },
            None,
        );
    }
    let ledger = match open_solve_ledger(ledger_path, &project_label, mode) {
        Ok(ledger) => ledger,
        Err(output) => return (output, None),
    };
    let mut progress = Vec::new();
    let result =
        solve::solve_project_with_recompute(decoded, cards, &ledger, recompute, &mut progress);
    let completed = match &result {
        Ok(outcome) if matches!(outcome.status, SolveRunStatus::Completed) => Some((
            outcome.run.clone(),
            outcome.prior_stages as usize + outcome.stages.len(),
            outcome.recompute.clone(),
        )),
        _ => None,
    };
    (
        render_solve_result(mode, &project_label, result, &progress),
        completed,
    )
}

pub(crate) fn append_settle_summary(
    out: &mut CommandOutput,
    mode: OutputMode,
    coarse: Option<&voi_settle::CoarseAnswer>,
    steps: &[voi_settle::SettleStepLog],
    stop_reason: Option<&str>,
    advice: Option<&str>,
    next_command: Option<&str>,
) {
    match mode {
        OutputMode::Text => {
            if let Some(c) = coarse {
                let _ = writeln!(out.stdout, "coarse_answer={}", escape_text(&c.format_line()));
            }
            for step in steps {
                let _ = writeln!(out.stderr, "{}", step.format_line());
            }
            if let Some(reason) = stop_reason {
                let _ = writeln!(out.stdout, "stop_reason={}", escape_text(reason));
            }
            if let Some(adv) = advice {
                let _ = writeln!(out.stdout, "advice={}", escape_text(adv));
            }
            if let Some(cmd) = next_command {
                let _ = writeln!(out.stdout, "next_command={}", escape_text(cmd));
            }
        }
        OutputMode::Json => {
            if let Some(c) = coarse {
                inject_json_field(&mut out.stdout, "coarse_answer", &c.to_json());
            }
            if !steps.is_empty() {
                let mut arr = String::from("[");
                for (i, step) in steps.iter().enumerate() {
                    if i > 0 {
                        arr.push(',');
                    }
                    arr.push_str(&step.to_json());
                }
                arr.push(']');
                inject_json_field(&mut out.stdout, "settle_steps", &arr);
            }
            if let Some(reason) = stop_reason {
                inject_json_field(
                    &mut out.stdout,
                    "stop_reason",
                    &crate::import::json_string(reason),
                );
            }
            if let Some(adv) = advice {
                inject_json_field(&mut out.stdout, "advice", &crate::import::json_string(adv));
            }
            if let Some(cmd) = next_command {
                inject_json_field(
                    &mut out.stdout,
                    "next_command",
                    &crate::import::json_string(cmd),
                );
            }
        }
    }
}

/// Quote exactly one CLI argument in a suggested shell command.
fn for_shell(word: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "/._-+=:,@%".contains(c);
    if !word.is_empty() && word.chars().all(plain) {
        word.to_owned()
    } else {
        format!("'{}'", word.replace('\'', "'\\''"))
    }
}

fn resume_path(run_id: &str, ledger_path: &Path, mode: OutputMode) -> CommandOutput {
    let ledger = match open_solve_ledger(ledger_path, run_id, mode) {
        Ok(ledger) => ledger,
        Err(output) => return output,
    };
    let gate = fs_exec::CancelGate::new_clock_free();
    let started = std::time::Instant::now();
    let mut clock = move || started.elapsed().as_secs_f64();
    let mut progress = Vec::new();
    let result = resume_solve(&ledger, &gate, &mut clock, run_id, &mut progress);
    render_solve_result(mode, run_id, result, &progress)
}

fn solve_path_with_settle_and_recompute(
    project: &Path,
    ledger_path: &Path,
    declared_cards: &[(CardPackKind, PathBuf)],
    settle: voi_settle::SettleOptions,
    recompute: recompute_fork::RecomputeOptions,
    mode: OutputMode,
) -> CommandOutput {
    let (out, _) = solve_path_with_settle_inner(
        "solve",
        project,
        ledger_path,
        declared_cards,
        settle,
        recompute,
        mode,
    );
    out
}

#[allow(clippy::type_complexity)]
fn solve_path_with_settle_inner(
    verb: &'static str,
    project: &Path,
    ledger_path: &Path,
    declared_cards: &[(CardPackKind, PathBuf)],
    settle: voi_settle::SettleOptions,
    recompute: recompute_fork::RecomputeOptions,
    mode: OutputMode,
) -> (
    CommandOutput,
    Option<(
        String,
        usize,
        Vec<recompute_fork::StageRecomputeRecord>,
        Option<voi_settle::CoarseAnswer>,
        Vec<voi_settle::SettleStepLog>,
        Option<&'static str>,
        Option<String>,
        Option<String>,
    )>,
) {
    let project_label = project.to_string_lossy();
    let template = voi_settle::CommandTemplate::from_cli(
        verb,
        project,
        ledger_path,
        declared_cards,
        None,
        settle,
        &recompute,
    );
    if !settle.until_decided && settle.within_s.is_none() && settle.memory_bytes.is_none() {
        let start = std::time::Instant::now();
        let (mut out, completed) =
            solve_path_with_run(project, ledger_path, declared_cards, recompute, mode);
        let wall_s = start.elapsed().as_secs_f64();
        if let Some((ref run_id, stages_completed, ref rec_log)) = completed
            && let Ok(ledger) = open_solve_ledger(ledger_path, &project_label, mode)
            && let Ok(decoded) = read_project_for_solve(project, mode)
            && let Some((_, advice, next_cmd, _)) = voi_settle::inspect_completed_cooling_run(
                &ledger,
                run_id,
                Some(&decoded.spec),
                Some((&[], rec_log, wall_s)),
                Some(&template),
            )
        {
            if verb == "solve" && advice.is_some() {
                append_settle_summary(
                    &mut out,
                    mode,
                    None,
                    &[],
                    None,
                    advice.as_deref(),
                    next_cmd.as_deref(),
                );
            }
            return (
                out,
                Some((
                    run_id.clone(),
                    stages_completed,
                    rec_log.clone(),
                    None,
                    Vec::new(),
                    None,
                    advice,
                    next_cmd,
                )),
            );
        }
        return (
            out,
            completed.map(|(r, s, rec)| (r, s, rec, None, Vec::new(), None, None, None)),
        );
    }

    let decoded = match read_project_for_solve(project, mode) {
        Ok(d) => d,
        Err(out) => return (out, None),
    };
    let cards = match admit_card_packs(declared_cards, mode) {
        Ok(c) => c,
        Err(out) => return (out, None),
    };
    let findings = decoded.findings();
    if !findings.is_empty() {
        let mut stderr = String::new();
        for finding in &findings {
            let diagnostic = Diagnostic::new(
                verb,
                finding.code,
                finding.what.clone(),
                finding.fix.clone(),
            )
            .with_subject(project_label.to_string());
            stderr.push_str(&format_diagnostic(mode, &diagnostic));
        }
        return (
            CommandOutput {
                exit_code: exit::REFUSED,
                stdout: format_result(mode, verb, "refused", &project_label, None, findings.len()),
                stderr,
            },
            None,
        );
    }
    let ledger = match open_solve_ledger(ledger_path, &project_label, mode) {
        Ok(l) => l,
        Err(out) => return (out, None),
    };

    if settle.until_decided {
        let settled = match voi_settle::run_cooling_until_decided(
            &ledger,
            &decoded,
            &cards,
            settle,
            &template,
            mode == OutputMode::Text,
        ) {
            Ok(s) => s,
            Err(refusal) => {
                return (
                    render_solve_result(mode, &project_label, Err(refusal), &[]),
                    None,
                );
            }
        };
        let completed = matches!(settled.final_outcome.status, SolveRunStatus::Completed)
            .then(|| {
                (
                    settled.final_outcome.run.clone(),
                    settled.final_outcome.prior_stages as usize
                        + settled.final_outcome.stages.len(),
                    settled.final_outcome.recompute.clone(),
                )
            });
        let mut out = render_solve_result(
            mode,
            &project_label,
            Ok(settled.final_outcome),
            &settled.final_progress,
        );
        if verb == "solve" || completed.is_none() {
            append_settle_summary(
                &mut out,
                mode,
                settled.coarse.as_ref(),
                &settled.steps,
                Some(settled.stop_reason),
                settled.advice.as_deref(),
                settled.next_command.as_deref(),
            );
        }
        return (
            out,
            completed.map(|(r, s, rec)| {
                (
                    r,
                    s,
                    rec,
                    settled.coarse,
                    settled.steps,
                    Some(settled.stop_reason),
                    settled.advice,
                    settled.next_command,
                )
            }),
        );
    }

    // Plain `--within` and/or `--memory` override without `--until-decided`.
    let started = std::time::Instant::now();
    let file_wall_s = decoded
        .spec
        .budgets
        .as_ref()
        .map_or(60.0, |b| b.solve_time.value);
    let file_mem = decoded
        .spec
        .budgets
        .as_ref()
        .map_or(64 * 1024 * 1024, |b| b.memory_bytes);
    let eff_wall = settle.within_s.unwrap_or(file_wall_s);
    let eff_mem = settle.memory_bytes.unwrap_or(file_mem);
    let overridden = match voi_settle::escalate_cooling_project(&decoded, None, eff_wall, eff_mem) {
        Ok(p) => p,
        Err(refusal) => {
            return (
                render_solve_result(mode, &project_label, Err(refusal), &[]),
                None,
            );
        }
    };
    let mut progress = Vec::new();
    let result = voi_settle::deadline(started, eff_wall).and_then(|end| {
        voi_settle::cooling_attempt(
            &ledger,
            &overridden,
            &cards,
            voi_settle::GeometryBasis::ImportedProject(decoded.hash()),
            &recompute,
            end,
            &mut progress,
        )
    });
    let completed = match &result {
        Ok(outcome) if matches!(outcome.status, SolveRunStatus::Completed) => Some((
            outcome.run.clone(),
            outcome.prior_stages as usize + outcome.stages.len(),
            outcome.recompute.clone(),
        )),
        _ => None,
    };
    let mut out = render_solve_result(mode, &project_label, result, &progress);
    let advice_pair = completed.as_ref().and_then(|(run_id, _, records)| {
        voi_settle::inspect_completed_cooling_run(
            &ledger,
            run_id,
            Some(&overridden.spec),
            Some((&[], records, started.elapsed().as_secs_f64())),
            Some(&template),
        )
        .map(|(_, a, c, _)| (a, c))
    });
    let (advice, next_cmd) = advice_pair.unwrap_or((None, None));
    if verb == "solve" && advice.is_some() {
        append_settle_summary(
            &mut out,
            mode,
            None,
            &[],
            None,
            advice.as_deref(),
            next_cmd.as_deref(),
        );
    }
    (
        out,
        completed.map(|(r, s, rec)| (r, s, rec, None, Vec::new(), None, advice, next_cmd)),
    )
}

#[cfg(test)]
fn run_workflow_path(
    project: &Path,
    ledger: &Path,
    cards: &[(CardPackKind, PathBuf)],
    mode: OutputMode,
) -> CommandOutput {
    run_workflow_path_with_settle_and_recompute(
        project,
        ledger,
        cards,
        voi_settle::SettleOptions::default(),
        recompute_fork::RecomputeOptions::default(),
        mode,
    )
}

fn run_workflow_path_with_settle_and_recompute(
    project: &Path,
    ledger: &Path,
    cards: &[(CardPackKind, PathBuf)],
    settle: voi_settle::SettleOptions,
    recompute: recompute_fork::RecomputeOptions,
    mode: OutputMode,
) -> CommandOutput {
    // 1. Validate
    let val_out = validate_path(project, mode);
    if val_out.exit_code != exit::SUCCESS {
        return val_out;
    }

    // 2. Solve (with optional --until-decided escalation loop and selective recompute).
    let (solve_out, completed) =
        solve_path_with_settle_inner("run", project, ledger, cards, settle, recompute, mode);
    let Some((run, stages_completed, rec_log, coarse, steps, stop_reason, advice, next_cmd)) =
        completed
    else {
        return solve_out;
    };
    let mut out = finish_workflow_with_recompute(
        project,
        ledger,
        solve_out,
        Some((run, stages_completed)),
        &rec_log,
        mode,
    );
    if out.exit_code == exit::SUCCESS
        && (settle.until_decided || advice.is_some() || next_cmd.is_some())
    {
        append_settle_summary(
            &mut out,
            mode,
            coarse.as_ref(),
            &steps,
            stop_reason,
            advice.as_deref(),
            next_cmd.as_deref(),
        );
    }
    out
}

fn finish_workflow(
    project: &Path,
    ledger: &Path,
    solve_out: CommandOutput,
    completed: Option<(String, usize)>,
    mode: OutputMode,
) -> CommandOutput {
    finish_workflow_with_recompute(project, ledger, solve_out, completed, &[], mode)
}

fn finish_workflow_with_recompute(
    project: &Path,
    ledger: &Path,
    solve_out: CommandOutput,
    completed: Option<(String, usize)>,
    recompute_log: &[recompute_fork::StageRecomputeRecord],
    mode: OutputMode,
) -> CommandOutput {
    let project_label = project.to_string_lossy();
    if solve_out.exit_code != exit::SUCCESS {
        return solve_out;
    }
    let Some((run, stages_completed)) = completed else {
        // A non-completed but zero-exit outcome (e.g. a budget stop rendered
        // as partial) is not a finished workflow; hand the solve output back
        // unchanged rather than inventing report and package artifacts.
        return solve_out;
    };

    // 3. Export the retained report and package for the exact sealed run.
    let report = match report::export_report("run", &run, Some(ledger), mode) {
        Ok(report) => report,
        Err(mut output) => {
            output.stderr = format!("{}{}", solve_out.stderr, output.stderr);
            return output;
        }
    };
    let package = match package::export_package("run", &run, Some(ledger), mode) {
        Ok(package) => package,
        Err(mut output) => {
            output.stderr = format!("{}{}", solve_out.stderr, output.stderr);
            return output;
        }
    };

    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"run\",\"status\":\"completed\",\"subject\":");
            push_json_string(&mut out, &project_label);
            out.push_str(",\"run\":");
            push_json_string(&mut out, &run);
            let _ = write!(out, ",\"stages_completed\":{stages_completed}");
            out.push_str(",\"report_html\":");
            push_json_string(&mut out, &report.html_path.to_string_lossy());
            out.push_str(",\"report_json\":");
            push_json_string(&mut out, &report.json_path.to_string_lossy());
            if let Some(field) = &report.field_path {
                out.push_str(",\"field_vtu\":");
                push_json_string(&mut out, &field.to_string_lossy());
            }
            out.push_str(",\"report_content_hash\":");
            push_json_string(&mut out, &report.content_hash);
            out.push_str(",\"verdict\":");
            push_json_string(&mut out, &report.verdict);
            out.push_str(",\"package\":");
            push_json_string(&mut out, &package.path.to_string_lossy());
            out.push_str(",\"package_root\":");
            push_json_string(&mut out, &package.merkle_root);
            out.push_str(",\"checker\":\"pass\"");
            recompute_fork::push_recompute_json_fields(&mut out, recompute_log);
            out.push_str("}\n");
            out
        }
        OutputMode::Text => {
            let mut out = format!(
                "status=completed\ncommand=run\nsubject={}\nrun={run}\nstages_completed={stages_completed}\nreport_html={}\nreport_json={}\nreport_content_hash={}\nverdict={}\npackage={}\npackage_root={}\nchecker=pass\n",
                escape_text(&project_label),
                escape_text(&report.html_path.to_string_lossy()),
                escape_text(&report.json_path.to_string_lossy()),
                report.content_hash,
                escape_text(&report.verdict),
                escape_text(&package.path.to_string_lossy()),
                package.merkle_root,
            );
            out.push_str(&recompute_fork::format_recompute_log_text(recompute_log));
            out
        }
    };
    let mut out = CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: solve_out.stderr,
    };
    run_answer::add_cooling(&mut out, &report.json_path, ledger, &run, mode);
    out
}

fn read_project_for_solve(
    path: &Path,
    mode: OutputMode,
) -> Result<fs_project::DecodedProject, CommandOutput> {
    let label = path.to_string_lossy();
    let refuse_input = |code: &str, message: String, fix: &str| {
        let diagnostic = Diagnostic::new("solve", code.to_string(), message, fix.to_string())
            .with_subject(label.to_string());
        refusal(
            mode,
            exit::INPUT,
            &diagnostic,
            Some(("solve", "refused", &label, None, 0)),
        )
    };
    let syntax = match path.extension().and_then(|extension| extension.to_str()) {
        Some("fsim") => ProjectSyntax::Sexpr,
        Some("json") => ProjectSyntax::Json,
        _ => {
            return Err(refuse_input(
                "cli-input-format",
                format!("project `{label}` has no admitted .fsim or .json extension"),
                "name canonical s-expression projects *.fsim and canonical JSON projects *.json",
            ));
        }
    };
    let metadata = std::fs::metadata(path).map_err(|error| {
        refuse_input(
            "cli-input-read",
            format!("cannot inspect project: {error}"),
            "provide a readable regular UTF-8 project file",
        )
    })?;
    if !metadata.is_file() || metadata.len() > MAX_PROJECT_BYTES {
        return Err(refuse_input(
            "cli-input-too-large",
            format!("project must be a regular file no larger than {MAX_PROJECT_BYTES} bytes"),
            "provide a stable bounded canonical project file",
        ));
    }
    let file = std::fs::File::open(path).map_err(|error| {
        refuse_input(
            "cli-input-read",
            format!("cannot open project: {error}"),
            "provide a readable regular UTF-8 project file",
        )
    })?;
    let mut source = String::new();
    file.take(MAX_PROJECT_BYTES.saturating_add(1))
        .read_to_string(&mut source)
        .map_err(|error| {
            refuse_input(
                "cli-input-read",
                format!("cannot read UTF-8 project: {error}"),
                "provide a readable regular UTF-8 project file",
            )
        })?;
    if u64::try_from(source.len()).map_or(true, |length| length > MAX_PROJECT_BYTES) {
        return Err(refuse_input(
            "cli-input-too-large",
            format!("project exceeded the {MAX_PROJECT_BYTES}-byte cap while being read"),
            "retry against a stable file no larger than the documented cap",
        ));
    }
    let decoded = fs_project::parse_file(&source, matches!(syntax, ProjectSyntax::Json)).map_err(
        |error| {
            let diagnostic = Diagnostic::new("solve", error.code, error.detail, error.hint)
                .with_subject(label.to_string());
            refusal(
                mode,
                exit::REFUSED,
                &diagnostic,
                Some(("solve", "refused", &label, None, 1)),
            )
        },
    )?;
    Ok(decoded)
}

/// What to do when a ledger file does not open. One that another run is using is sound and opens later.
pub(crate) fn ledger_open_fix(
    error: &fs_ledger::LedgerError,
    otherwise: &'static str,
) -> &'static str {
    if matches!(error, fs_ledger::LedgerError::Busy { .. }) {
        "another run is using this file; run this again when that one has finished, or give this run a ledger file of its own"
    } else {
        otherwise
    }
}

fn open_solve_ledger(
    path: &Path,
    subject: &str,
    mode: OutputMode,
) -> Result<fs_ledger::Ledger, CommandOutput> {
    let Some(ledger_path) = path.to_str() else {
        let diagnostic = Diagnostic::new(
            "solve",
            "cli-solve-ledger-path",
            "the ledger path is not valid UTF-8",
            "pass a UTF-8 ledger path",
        )
        .with_subject(subject.to_string());
        return Err(refusal(
            mode,
            exit::INPUT,
            &diagnostic,
            Some(("solve", "refused", subject, None, 0)),
        ));
    };
    fs_ledger::Ledger::open(ledger_path).map_err(|error| {
        let diagnostic = Diagnostic::new(
            "solve",
            "cli-solve-ledger-open",
            format!("cannot open ledger `{ledger_path}`: {error}"),
            ledger_open_fix(
                &error,
                "pass a writable ledger path; the same ledger the import wrote into",
            ),
        )
        .with_subject(subject.to_string());
        refusal(
            mode,
            exit::INPUT,
            &diagnostic,
            Some(("solve", "refused", subject, None, 0)),
        )
    })
}

fn render_solve_result(
    mode: OutputMode,
    subject: &str,
    result: Result<SolveOutcome, SolveRefusal>,
    progress: &[String],
) -> CommandOutput {
    let mut stderr = String::new();
    match mode {
        OutputMode::Json => {
            for line in progress {
                stderr.push_str(line);
                stderr.push('\n');
            }
        }
        OutputMode::Text => {}
    }
    match result {
        Ok(outcome) => render_solve_success(mode, subject, &outcome, stderr),
        Err(solve_refusal) => render_solve_refusal(mode, subject, &solve_refusal, stderr),
    }
}

/// TIME from ps is process CPU, including time before the solve. Use it
/// only as an upper estimate of CPU consumed by a fresh invocation.
fn low_cpu_usage(time: &str, elapsed: f64) -> Option<f64> {
    // macOS mm:ss.cc and Linux hh:mm:ss. Leave a second for display rounding.
    let (prefix, seconds) = time.trim().rsplit_once(':')?;
    let (hours, minutes) = prefix.split_once(':').unwrap_or(("0", prefix));
    let minutes = minutes.parse::<u32>().ok()?;
    let seconds = seconds.parse::<f64>().ok()?;
    if !(0.0..60.0).contains(&seconds) {
        return None;
    }
    let cpu = f64::from(hours.parse::<u32>().ok()?) * 3600.0 + f64::from(minutes) * 60.0 + seconds;
    (cpu + 1.0 < 0.5 * elapsed).then_some(cpu)
}

fn waiting_hint(elapsed: f64) -> Option<String> {
    // Best effort, after the solver has stopped. A fixed system command
    // reads this process only. It affects neither admission nor the ledger.
    if !cfg!(any(target_os = "macos", target_os = "linux")) || elapsed < 5.0 {
        return None;
    }
    let output = std::process::Command::new("/bin/ps")
        .env_clear()
        .env("LC_ALL", "C")
        .arg("-p")
        .arg(std::process::id().to_string())
        .args(["-o", "time="])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let cpu = low_cpu_usage(std::str::from_utf8(&output.stdout).ok()?, elapsed)?;
    let seconds = if cpu < 1.0 {
        "under 1".to_owned()
    } else {
        format!("about {}", cli_output::figure(cpu))
    };
    Some(format!(
        "The entire process used {seconds} s of CPU time. Much of the elapsed time was spent waiting. "
    ))
}

#[test]
fn a_slow_solve_suggests_waiting_only_when_process_time_is_low() {
    assert_eq!(low_cpu_usage("  0:07.25\n", 93.0), Some(7.25));
    assert_eq!(low_cpu_usage("00:01:06", 300.0), Some(66.0));
    assert_eq!(low_cpu_usage("1:25.80", 93.0), None);
    assert_eq!(low_cpu_usage("00:00:04", 10.0), None);
    assert_eq!(low_cpu_usage("00:60", 360.0), None);
    assert_eq!(low_cpu_usage("unavailable", 93.0), None);
}

/// The line of the project a reader has to raise after a run met its limit.
/// Resuming such a run is refused, because what it has used counts.
fn budget_fix(resource: &str, granted: f64, elapsed: Option<f64>) -> String {
    let hint = elapsed.and_then(waiting_hint).unwrap_or_default();
    let (setting, unit, retry) = match resource {
        "memory-bytes" => (":memory-bytes", "", "To continue,"),
        _ => (
            ":solve-time",
            " s",
            "On a busy machine, try the unchanged project again when the load is lower. Otherwise,",
        ),
    };
    format!(
        "{hint}`--resume` counts the budget already spent. {retry} raise `{setting}` in the project's budgets (now {granted}{unit}) and start a new run"
    )
}

fn render_solve_success(
    mode: OutputMode,
    subject: &str,
    outcome: &SolveOutcome,
    mut stderr: String,
) -> CommandOutput {
    {
        {
            if mode == OutputMode::Text {
                for stage in &outcome.stages {
                    let _ = writeln!(
                        stderr,
                        "STAGE {} ok wall_s={} receipt={}",
                        stage.stage, stage.wall_s, stage.receipt
                    );
                }
            }
            let (status, exit_code) = match &outcome.status {
                SolveRunStatus::Completed => ("completed", exit::SUCCESS),
                SolveRunStatus::BudgetExceeded { .. } => ("budget-exceeded", exit::BUDGET),
                SolveRunStatus::Cancelled => ("cancelled", exit::CANCELLED),
            };
            if let SolveRunStatus::BudgetExceeded {
                resource,
                used,
                granted,
            } = &outcome.status
            {
                // The driver charges one core for elapsed time. A resumed
                // budget can include work done by another process.
                let elapsed =
                    (*resource != "memory-bytes" && outcome.prior_stages == 0).then_some(*used);
                let limit = if *resource == "memory-bytes" {
                    format!("using {used} of {granted} bytes of memory")
                } else {
                    format!(
                        "after {} s of elapsed time (the project allows {granted} s)",
                        cli_output::figure(*used)
                    )
                };
                let diagnostic = Diagnostic::new(
                    "solve",
                    "cli-solve-budget-exceeded",
                    format!("the run stopped {limit}. The finished stages stay in the ledger"),
                    budget_fix(resource, *granted, elapsed),
                )
                .with_subject(subject.to_string());
                stderr.push_str(&format_diagnostic(mode, &diagnostic));
            }
            let stages_completed = outcome.prior_stages as usize + outcome.stages.len();
            let stdout = match mode {
                OutputMode::Json => {
                    let mut out = String::from("{\"schema\":");
                    push_json_string(&mut out, RESULT_SCHEMA);
                    out.push_str(",\"command\":\"solve\",\"status\":");
                    push_json_string(&mut out, status);
                    out.push_str(",\"subject\":");
                    push_json_string(&mut out, subject);
                    out.push_str(",\"run\":");
                    push_json_string(&mut out, &outcome.run);
                    let _ = write!(out, ",\"stages_completed\":{stages_completed}");
                    if let Some(receipt) = &outcome.run_receipt {
                        out.push_str(",\"run_receipt\":");
                        push_json_string(&mut out, receipt);
                    }
                    recompute_fork::push_recompute_json_fields(&mut out, &outcome.recompute);
                    out.push_str("}\n");
                    out
                }
                OutputMode::Text => {
                    let mut out = format!(
                        "status={status}\ncommand=solve\nsubject={}\nrun={}\nstages_completed={stages_completed}\n",
                        escape_text(subject),
                        outcome.run,
                    );
                    if let Some(receipt) = &outcome.run_receipt {
                        let _ = writeln!(out, "run_receipt={receipt}");
                    }
                    out.push_str(&recompute_fork::format_recompute_log_text(&outcome.recompute));
                    out
                }
            };
            CommandOutput {
                exit_code,
                stdout,
                stderr,
            }
        }
    }
}

fn render_solve_refusal(
    mode: OutputMode,
    subject: &str,
    solve_refusal: &SolveRefusal,
    mut stderr: String,
) -> CommandOutput {
    {
        {
            let (status, exit_code) = if solve_refusal.dependency.is_some() {
                ("unavailable", exit::UNAVAILABLE)
            } else if solve_refusal.code == "cli-solve-budget" {
                ("budget_exceeded", exit::BUDGET)
            } else if solve_refusal.code == "cli-solve-cancelled" {
                ("cancelled", exit::CANCELLED)
            } else {
                ("refused", exit::REFUSED)
            };
            let mut message = solve_refusal.what.clone();
            if let Some(op) = solve_refusal.recorded_op {
                let _ = write!(message, "; refusal retained as ledger operation {op}");
            }
            let diagnostic = Diagnostic::new(
                "solve",
                solve_refusal.code.to_string(),
                message,
                solve_refusal.fix.clone(),
            )
            .with_subject(subject.to_string());
            stderr.push_str(&format_diagnostic(mode, &diagnostic));
            let stdout = match mode {
                OutputMode::Json => {
                    let mut out = String::from("{\"schema\":");
                    push_json_string(&mut out, RESULT_SCHEMA);
                    out.push_str(",\"command\":\"solve\",\"status\":");
                    push_json_string(&mut out, status);
                    out.push_str(",\"subject\":");
                    push_json_string(&mut out, subject);
                    if let Some(run) = &solve_refusal.run {
                        out.push_str(",\"run\":");
                        push_json_string(&mut out, run);
                    }
                    if let Some(stage) = solve_refusal.stage {
                        out.push_str(",\"stage\":");
                        push_json_string(&mut out, stage);
                    }
                    if let Some(dependency) = solve_refusal.dependency {
                        out.push_str(",\"dependency\":");
                        push_json_string(&mut out, dependency);
                    }
                    out.push_str("}\n");
                    out
                }
                OutputMode::Text => {
                    let mut out = format!(
                        "status={status}\ncommand=solve\nsubject={}\n",
                        escape_text(subject)
                    );
                    if let Some(run) = &solve_refusal.run {
                        let _ = writeln!(out, "run={run}");
                    }
                    if let Some(stage) = solve_refusal.stage {
                        let _ = writeln!(out, "stage={stage}");
                    }
                    if let Some(dependency) = solve_refusal.dependency {
                        let _ = writeln!(out, "dependency={dependency}");
                    }
                    out
                }
            };
            CommandOutput {
                exit_code,
                stdout,
                stderr,
            }
        }
    }
}

fn read_raw_import_source(
    path: &Path,
    source_cap: usize,
    mode: OutputMode,
    project: &str,
) -> Result<Vec<u8>, CommandOutput> {
    let label = path.to_string_lossy();
    let cap = u64::try_from(source_cap).unwrap_or(u64::MAX);
    let metadata = std::fs::metadata(path).map_err(|error| {
        import_input_refusal(
            mode,
            project,
            "cli-import-source-read",
            format!("cannot inspect source `{label}`: {error}"),
            "provide the readable regular raw geometry file named by this import attempt",
        )
    })?;
    if !metadata.is_file() || metadata.len() > cap {
        return Err(import_input_refusal(
            mode,
            project,
            "cli-import-source-size",
            format!("raw source must be a regular file no larger than {cap} bytes"),
            "reduce the source or use the library surface with an explicitly budgeted envelope",
        ));
    }
    let file = std::fs::File::open(path).map_err(|error| {
        import_input_refusal(
            mode,
            project,
            "cli-import-source-read",
            format!("cannot open source `{label}`: {error}"),
            "provide the readable regular raw geometry file named by this import attempt",
        )
    })?;
    let mut bytes = Vec::new();
    file.take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            import_input_refusal(
                mode,
                project,
                "cli-import-source-read",
                format!("cannot read source `{label}`: {error}"),
                "retry against a stable regular raw geometry file",
            )
        })?;
    if u64::try_from(bytes.len()).map_or(true, |length| length > cap) {
        return Err(import_input_refusal(
            mode,
            project,
            "cli-import-source-size",
            format!("raw source exceeded the {cap}-byte cap while being read"),
            "retry against a stable source no larger than the documented cap",
        ));
    }
    Ok(bytes)
}

fn format_import_success(
    mode: OutputMode,
    project: &str,
    ledger: &str,
    run: &GeometryImportRun,
) -> CommandOutput {
    let project_hash = run.project_hash.to_hex();
    let summary = run.summary_artifact.to_hex();
    let stdout = match mode {
        OutputMode::Text => format!(
            "status=ok\ncommand=import\nproject={}\nproject_hash={project_hash}\nledger={}\nop_id={}\nsummary_artifact={summary}\nartifact_count={}\nassignment_table={}\nauthority=retained-import-and-assignment-evidence\nno_claim={}\n",
            escape_text(project),
            escape_text(ledger),
            run.op_id,
            run.artifacts.len(),
            escape_text(&run.assignment_table),
            escape_text(GeometryImportRun::no_claim()),
        ),
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"import\",\"status\":\"ok\",\"project\":");
            push_json_string(&mut out, project);
            out.push_str(",\"project_hash\":");
            push_json_string(&mut out, &project_hash);
            out.push_str(",\"ledger\":");
            push_json_string(&mut out, ledger);
            let _ = write!(out, ",\"op_id\":{},\"summary_artifact\":", run.op_id);
            push_json_string(&mut out, &summary);
            let _ = write!(out, ",\"artifact_count\":{}", run.artifacts.len());
            out.push_str(",\"assignment_table\":");
            push_json_string(&mut out, &run.assignment_table);
            out.push_str(
                ",\"authority\":\"retained-import-and-assignment-evidence\",\"no_claim\":",
            );
            push_json_string(&mut out, GeometryImportRun::no_claim());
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

fn import_refusal(
    mode: OutputMode,
    project: &str,
    code: impl Into<String>,
    message: impl Into<String>,
    fix: impl Into<String>,
) -> CommandOutput {
    refusal(
        mode,
        exit::REFUSED,
        &Diagnostic::new("import", code, message, fix).with_subject(project),
        Some(("import", "refused", project, None, 1)),
    )
}

fn import_input_refusal(
    mode: OutputMode,
    project: &str,
    code: impl Into<String>,
    message: impl Into<String>,
    fix: impl Into<String>,
) -> CommandOutput {
    refusal(
        mode,
        exit::INPUT,
        &Diagnostic::new("import", code, message, fix).with_subject(project),
        Some(("import", "refused", project, None, 0)),
    )
}

fn validate_path(path: &Path, mode: OutputMode) -> CommandOutput {
    let label = path.to_string_lossy();
    let syntax = match path.extension().and_then(|extension| extension.to_str()) {
        Some("fsim") => ProjectSyntax::Sexpr,
        Some("json") => ProjectSyntax::Json,
        _ => {
            return refusal(
                mode,
                exit::INPUT,
                &Diagnostic::new(
                    "validate",
                    "cli-input-format",
                    format!("project `{label}` has no admitted .fsim or .json extension"),
                    "name canonical s-expression projects *.fsim and canonical JSON projects *.json",
                )
                .with_subject(label.as_ref()),
                Some(("validate", "refused", label.as_ref(), None, 0)),
            );
        }
    };

    let metadata = match std::fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => {
            return input_error(mode, &label, format!("cannot inspect project: {error}"));
        }
    };
    if !metadata.is_file() {
        return input_error(
            mode,
            &label,
            "project path is not a regular file".to_string(),
        );
    }
    if metadata.len() > MAX_PROJECT_BYTES {
        return refusal(
            mode,
            exit::INPUT,
            &Diagnostic::new(
                "validate",
                "cli-input-too-large",
                format!(
                    "project is {} bytes; the CLI cap is {MAX_PROJECT_BYTES}",
                    metadata.len()
                ),
                "reduce the project description or split external payloads into content-addressed artifacts",
            )
            .with_subject(label.as_ref()),
            Some(("validate", "refused", label.as_ref(), None, 0)),
        );
    }
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) => return input_error(mode, &label, format!("cannot open project: {error}")),
    };
    let mut source = String::new();
    match file
        .take(MAX_PROJECT_BYTES.saturating_add(1))
        .read_to_string(&mut source)
    {
        Ok(_) => {}
        Err(error) => {
            return input_error(mode, &label, format!("cannot read UTF-8 project: {error}"));
        }
    }
    if u64::try_from(source.len()).map_or(true, |length| length > MAX_PROJECT_BYTES) {
        return refusal(
            mode,
            exit::INPUT,
            &Diagnostic::new(
                "validate",
                "cli-input-too-large",
                format!("project exceeded the {MAX_PROJECT_BYTES}-byte cap while being read"),
                "retry against a stable file no larger than the documented cap",
            )
            .with_subject(label.as_ref()),
            Some(("validate", "refused", label.as_ref(), None, 0)),
        );
    }
    validate_loaded(&label, &source, syntax, mode)
}

fn input_error(mode: OutputMode, project: &str, message: String) -> CommandOutput {
    refusal(
        mode,
        exit::INPUT,
        &Diagnostic::new(
            "validate",
            "cli-input-read",
            message,
            "provide a readable regular UTF-8 project file",
        )
        .with_subject(project),
        Some(("validate", "refused", project, None, 0)),
    )
}

fn validate_loaded(
    project: &str,
    source: &str,
    syntax: ProjectSyntax,
    mode: OutputMode,
) -> CommandOutput {
    let decoded = match fs_project::parse_file(source, matches!(syntax, ProjectSyntax::Json)) {
        Ok(decoded) => decoded,
        Err(error) => {
            return refusal(
                mode,
                exit::REFUSED,
                &Diagnostic::new("validate", error.code, error.detail, error.hint)
                    .with_subject(project),
                Some(("validate", "refused", project, None, 0)),
            );
        }
    };

    let mut findings = decoded.findings();
    if let Err(default_violations) = fs_project::audit_default_receipts(&decoded.defaults) {
        findings.extend(default_violations);
    }
    if !findings.is_empty() {
        let mut stderr = String::new();
        for finding in &findings {
            let diagnostic = Diagnostic::new(
                "validate",
                finding.code,
                finding.what.clone(),
                finding.fix.clone(),
            )
            .with_subject(project);
            stderr.push_str(&format_diagnostic(mode, &diagnostic));
        }
        return CommandOutput {
            exit_code: exit::REFUSED,
            stdout: format_result(mode, "validate", "refused", project, None, findings.len()),
            stderr,
        };
    }

    let hash = decoded.hash().to_hex();
    let default_count = decoded.defaults.len();
    let has_canonicalization = decoded.canonicalization.is_some();
    let stdout = match mode {
        OutputMode::Text => {
            let project = escape_text(project);
            let mut out = format!(
                "status=ok\ncommand=validate\nproject={project}\nproject_hash={hash}\nfsim_version={}\nfinding_count=0\nauthority={VALIDATION_AUTHORITY}\nno_claim={VALIDATION_NO_CLAIM}\n",
                fs_project::FSIM_VERSION
            );
            if default_count > 0 {
                let _ = writeln!(out, "default_receipt_count={default_count}");
                for receipt in &decoded.defaults {
                    let _ = writeln!(
                        out,
                        "default_receipt={}={} ({})",
                        escape_text(&receipt.field),
                        escape_text(&receipt.value),
                        escape_text(receipt.rationale)
                    );
                }
            }
            out
        }
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"validate\",\"status\":\"ok\",\"project\":");
            push_json_string(&mut out, project);
            out.push_str(",\"project_hash\":");
            push_json_string(&mut out, &hash);
            let _ = write!(
                out,
                ",\"fsim_version\":{},\"finding_count\":0,\"default_receipt_count\":{default_count},\"canonicalization_receipt\":{has_canonicalization},\"defaults\":[",
                fs_project::FSIM_VERSION
            );
            for (index, receipt) in decoded.defaults.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str("{\"field\":");
                push_json_string(&mut out, &receipt.field);
                out.push_str(",\"value\":");
                push_json_string(&mut out, &receipt.value);
                out.push_str(",\"rationale\":");
                push_json_string(&mut out, receipt.rationale);
                out.push('}');
            }
            out.push_str("],\"authority\":");
            push_json_string(&mut out, VALIDATION_AUTHORITY);
            out.push_str(",\"no_claim\":");
            push_json_string(&mut out, VALIDATION_NO_CLAIM);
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
