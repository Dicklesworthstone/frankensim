//! `frankensim --help` and `frankensim help all`.
//!
//! The first page shows six commands to start with. [`VERBS`] lists commands by subject and gives one example each. An
//! example with a word in `<angle brackets>` is a form to fill in. Every other example runs as it stands from the root
//! of the source tree; `tests/open_any_file.rs` runs them.

use std::fmt::Write as _;
use std::path::Path;

/// One command: how it is called, what it does, and an example of its arguments.
struct Verb {
    name: &'static str,
    does: &'static str,
    example: &'static str,
}

const fn verb(name: &'static str, does: &'static str, example: &'static str) -> Verb {
    Verb {
        name,
        does,
        example,
    }
}

/// The page for `frankensim --help`.
pub(crate) const SHORT: &str = "\
FrankenSim solves the physics problem in a file, and says how far to trust the answer.

  frankensim run <file>             solve a file; the answer names its run
      frankensim run examples/assemblies/drum_strike.fsim
  frankensim explain <run>          the verdict on a run, and the reasons for it
      frankensim explain <run>
  frankensim report <run>           the full report on a run
      frankensim report <run>
  frankensim compare <run> <run>    what changed between two runs, and whether that is more than their errors
      frankensim compare <first run> <second run>
  frankensim package <run>          a file that lets someone else check a run without this program
      frankensim package <run>
  frankensim new <what> <file>      a heatsink, slab, wall, pipe, bracket or kitchen in a few lines to edit and run
      frankensim new heatsink my-heatsink.txt

Runs are kept in ./frankensim.db. To keep them in another file, add its name: `frankensim run my.txt other.db`.
`--json` before a command gives its answer as JSON.
`frankensim help all` lists every command. `frankensim <command> --help` gives the options of one.
";

/// The page for `frankensim run --help`.
pub(crate) const RUN: &str = "\
frankensim run <file> [ledger.db] [options]

Reads what the file holds and solves it with the command that owns it: a cooling project, an assembly, a
FrankenScript program, a study, a system scene, a cooling scene or network, an electrothermal scene, a kitchen, an
electrical network, a layered wall or pipe, a rolling bearing, a CAD part (STEP or STL), or a finite-element deck
of Abaqus, CalculiX or Nastran. Each command keeps its own options.
For a point table, give the design and measured coordinates and use --unit if the column names have no units.
For frequency responses, an optional second CSV gives the expected modes. Put it before the ledger name.
The run is kept in the ledger, ./frankensim.db unless you name one.

Material cards, interface cards and geometry that the file names are looked for in its folder, in packs/ inside it
and in ../packs. What was found is printed.

  --materials <pack>        use this material card instead (may repeat)
  --interfaces <pack>       use this interface card instead (may repeat)
  --analysis <kind>         assemblies: transient, stationary, modal or harmonic
  --until-decided           refine a cooling project or assembly while computation can settle the verdict
                            a missing measurement or a limit can leave the answer indeterminate
  --within <time>           allow this much time for the first solve and all retries together (e.g. 2m)
  --memory <size>           set the memory budget from the first solve onward (e.g. 256MiB)
  --force-reuse <stage>     require a verified cache hit at that stage on every attempt (may repeat)
  --force-slack-reuse       require a reusable conduction field or assembly trajectory
  --what-would-change       cooling projects: how far each declared input can move before the answer changes
      [--free <input>[=<low>..<high>]]...   only these inputs, in SI units
  --show-full               short files (`frankensim new`): print the full project, and solve nothing
  --steps <n>               programs: stop after this many new stages
  --resume <run>            continue a saved assembly or study
  --budget <n>              studies only, limit the additional work in this invocation

  frankensim run examples/assemblies/drum_strike.fsim
  frankensim run examples/heatsink-fan/heatsink-fan.fsim
  frankensim run examples/system/quarter_car.json
  frankensim run examples/layers/brick-wall.json
  frankensim run examples/as-built/ball-plate.csv --tolerance 1um
  frankensim run examples/modes/plate.csv examples/modes/plate-theory.csv
  frankensim run examples/heatsink-fan/heatsink.stl --unit m --wall 4mm
  frankensim run examples/static-deck/cantilever.inp
";

const KITCHEN: &str = "crates/fs-cli/tests/";

/// Every command by subject. `@` in an example stands for the folder of the kitchen tests, which hold the input files.
const VERBS: &[(&str, &[Verb])] = &[
    (
        "Solve a file",
        &[
            verb(
                "run",
                "solve any input file with the command that owns it",
                "examples/system/quarter_car.json",
            ),
            verb(
                "validate",
                "check a cooling project or a kitchen without solving it",
                "data/reference-project/cooling-radiation-only.fsim",
            ),
            verb(
                "new",
                "write a heatsink, slab, wall, pipe, bracket or kitchen in a dozen lines, to change and to run",
                "heatsink <file>",
            ),
            verb(
                "import",
                "bring a cooling project's geometry into a ledger",
                "examples/heatsink-fan/heatsink-fan.fsim examples/heatsink-fan/heatsink.stl frankensim.db --unit m --max-hole-edges 0",
            ),
            verb(
                "solve",
                "solve an imported cooling project",
                "<project.fsim> <ledger.db> --materials <pack>",
            ),
            verb(
                "plan",
                "check a FrankenScript program without running it",
                "examples/heatsink-fan/heatsink-fan.fs",
            ),
            verb(
                "study",
                "search a family of designs, or propagate uncertainty through one",
                "examples/studies/forced_oscillator_adjoint.fsim frankensim.db",
            ),
            verb(
                "discover",
                "find material or interface cards for the properties and conditions you need",
                "<request.json> [<pack>...]",
            ),
            verb(
                "material",
                "compile a source folder or check a material pack",
                "compile <folder> <out> | check <folder|pack|name>",
            ),
        ],
    ),
    (
        "Read a run",
        &[
            verb(
                "fork",
                "run a stored solve or assembly again with some inputs changed, reusing the rest; forks are not merged",
                "<run> --set <name>=<value>",
            ),
            verb(
                "explain",
                "the verdict on a run, and the reasons for it",
                "<run>",
            ),
            verb("report", "the full report on a run", "<run>"),
            verb(
                "compare",
                "what changed between two runs",
                "<first run> <second run>",
            ),
            verb(
                "package",
                "a file that lets someone else check a run",
                "<run>",
            ),
            verb(
                "lineage",
                "everything one stored result was made from",
                "<result hash> <ledger.db>",
            ),
            verb(
                "replay-audit",
                "whether two ledgers hold the same results",
                "<first.db> <second.db>",
            ),
            verb(
                "mesh export",
                "write a stored mesh as glb, 3mf or vtk",
                "<mesh hash> <ledger.db> --format vtk --out <file>",
            ),
            verb(
                "table export",
                "write a stored solution as csv or arrow",
                "<solution hash> <ledger.db> --format csv --out <file>",
            ),
        ],
    ),
    (
        "Heat and air",
        &[
            verb(
                "cooling-network",
                "temperatures of a network of solids, contacts and air flows",
                "examples/cooling-network/fan-hotspot.json",
            ),
            verb(
                "cooling-network-uq",
                "the same network with uncertain inputs",
                "examples/cooling-network/fan-hotspot.json examples/cooling-network/uq-fan-hotspot.json",
            ),
            verb(
                "cooling-component-design",
                "the most power each part may dissipate within its limits",
                "examples/cooling-network/adjoint-component-contact-pulse.json examples/cooling-network/allocate-component-pulse.json",
            ),
            verb(
                "cooling-cht",
                "air flow and heat in solids together, in three dimensions",
                "examples/cooling-cht/compact-board.json",
            ),
            verb(
                "electrothermal",
                "electric current and the heat it makes",
                "<scene.json>",
            ),
            verb(
                "layers",
                "heat through a wall or a pipe of several layers, and how warm each face is",
                "examples/layers/brick-wall.json",
            ),
            verb(
                "heat-deck",
                "steady temperatures in a part from an Abaqus or CalculiX heat-transfer deck",
                "examples/heat-deck/fin.inp",
            ),
            verb(
                "chiller-map",
                "one operating point from a chiller's ASHRAE 205 table",
                "<rs0001.json> --evap-flow-m3-s <m3/s> --evap-leaving-k <K> --cond-flow-m3-s <m3/s> --cond-entering-k <K> --sequence <n> --license <licence>",
            ),
            verb(
                "fan-map",
                "one operating point from a fan's ASHRAE 205 table",
                "<rs0003.json> --pressure-pa <Pa> --flow-m3-s <m3/s> --license <licence>",
            ),
            verb(
                "moist-air",
                "properties of humid air or of ice",
                "--mode hw --pressure-pa 101325 --dry-k 298.15 --rh 0.5",
            ),
        ],
    ),
    (
        "Machines and electricity",
        &[
            verb(
                "system",
                "a device described as connected parts, with its energy account",
                "examples/system/quarter_car.json",
            ),
            verb(
                "acnet",
                "voltages, currents and faults of an alternating-current network",
                "<network.json>",
            ),
            verb(
                "extremum",
                "the least favourable admissible state of an electrical network",
                "<request.json>",
            ),
            verb(
                "pv-array",
                "voltages and currents of photovoltaic strings from a module datasheet",
                "<request.json>",
            ),
            verb(
                "machine-bearing",
                "stiffness, stress and life of one rolling bearing",
                "<bearing.json> --radial-n <N> --axial-n <N> --speed-rpm <rpm> --temp-k <K>",
            ),
            verb(
                "modes",
                "natural frequencies, damping and shapes from a measured hammer test",
                "examples/modes/plate.csv examples/modes/plate-theory.csv --from 300 --to 400",
            ),
            verb(
                "sound",
                "loudness, sharpness, roughness and tones of a recording",
                "data/listening/reed-sustained.wav --level 70",
            ),
            verb(
                "bore",
                "the resonances of a tube, and the notes they fall on, from its bore",
                "data/instruments/geometry/trumpet-bach-strad37-authored-v1/bore-open.tsv",
            ),
            verb(
                "as-built",
                "whether a finished part can lie inside its tolerance, from its measured points",
                "examples/as-built/ball-plate.csv --tolerance 1um",
            ),
            verb(
                "part",
                "a CAD part (STEP or STL): weight, thinnest wall, natural frequencies, bending and stress under a load",
                "examples/heatsink-fan/heatsink.stl --unit m --material aluminum-6061-T6",
            ),
            verb(
                "static-deck",
                "displacements, stresses and support forces in a part from an Abaqus, CalculiX \
                 or Nastran static deck",
                "examples/static-deck/cantilever.inp",
            ),
            verb(
                "frequency-deck",
                "natural frequencies and mode shapes of a part from an Abaqus, CalculiX or \
                 Nastran frequency deck",
                "examples/frequency-deck/cantilever.inp",
            ),
            verb(
                "structure-run",
                "static and buckling analysis of a three-dimensional frame (feature `structure`)",
                "<request.json> <out_dir>",
            ),
        ],
    ),
    (
        "Commercial kitchens",
        &[
            verb(
                "kitchen-run",
                "temperatures, food safety, air and energy of a kitchen in service",
                "@kitchen_wasm_parity/mall_qsr_400.request.json kitchen-results",
            ),
            verb(
                "kitchen-whatif",
                "what a list of changes would do to that kitchen",
                "@kitchen_wasm_parity/mall_qsr_400.request.json @kitchen_wasm_parity/mall_qsr_400.changes.json whatif-results",
            ),
            verb(
                "kitchen-uq",
                "the range of an appliance's results over uncertain inputs",
                "@kitchen_uq/fryer.spec.json uq-results",
            ),
            verb(
                "kitchen-opt",
                "the best cooking or chilling settings within limits",
                "cook-yield @kitchen_cook_yield/chicken_breasts.json opt-results",
            ),
            verb(
                "kitchen-delivery",
                "how food arrives after its trip in a bag",
                "@kitchen_delivery/fries_and_drumsticks.json delivery-results",
            ),
            verb(
                "kitchen-exemplars",
                "worked examples of whole kitchens",
                "run mall_qsr_lunch_burst",
            ),
            verb(
                "kitchen-wave4",
                "checks that one kitchen's fit carries over to another",
                "portability data/kitchens/scenarios/portability portability-results",
            ),
            verb(
                "kitchen-checkup",
                "what is wrong with an appliance, from timed probe readings",
                "@kitchen_checkup/fryer-240v-elements.spec.json @kitchen_checkup/fryer-240v-elements.readings.json checkup-results",
            ),
            verb(
                "kitchen-coldwatch",
                "what is wrong with a cold room, from its temperature log",
                "@kitchen_coldwatch/walk_in_cooler.request.json @kitchen_coldwatch/walk_in_cooler.made_up_log.csv coldwatch-results",
            ),
            verb(
                "kitchen-rush",
                "a service's tickets played through the stations and cooks",
                "@kitchen_rush/mall_lunch.request.json @kitchen_rush/mall_lunch.tickets.csv @kitchen_rush/menu_routes.json rush-results",
            ),
            verb(
                "kitchen-service",
                "voltages and fault currents of a kitchen's electrical panels",
                "@kitchen_wasm_parity/commissary_models_3200.request.json @kitchen_service/commissary_models_3200.wiring.json service-results",
            ),
            verb(
                "kitchen-capex",
                "when to switch your appliances on, and whether a purchase pays for itself",
                "demand-shave @kitchen_capex/quick_service_day.json capex-results",
            ),
            verb(
                "kitchen-spatial",
                "your crew at work in your kitchen: who waits, where people get in each other's way, one person more",
                "run @kitchen_spatial/morning_prep.json spatial-results",
            ),
            verb(
                "kitchen-motion",
                "arm and body movements of kitchen work",
                "run @kitchen_motion/speed_rack.json motion-results",
            ),
        ],
    ),
    (
        "Pictures",
        &[
            verb(
                "cinematic",
                "render a film of a stored motion",
                "storyboard <film.fscine> <motion>",
            ),
            verb(
                "frustum-parity",
                "a self-check of camera coverage and scoring on made-up numbers",
                "synthetic-self-test parity-results",
            ),
        ],
    ),
    (
        "This program",
        &[
            verb(
                "preflight",
                "whether this computer can run what you plan",
                "--memory-mib 512",
            ),
            verb(
                "vv-scorecard",
                "how the solvers did against measurements and exact answers",
                "vv-scorecard.json",
            ),
            verb(
                "vv-harvest",
                "run the comparisons behind that scorecard again",
                "--out-dir <folder>",
            ),
            verb(
                "surrogate",
                "compile a fast stand-in for a solved kitchen model",
                "compile <request.json> <ledger.db>",
            ),
            verb(
                "surrogate query",
                "ask that stand-in, with its error bars and whether it is still up to date",
                "<pack.fssurpk> <input>=<value> ...",
            ),
            verb(
                "assimilate",
                "correct a kitchen model with a night's readings",
                "<obs.json> <ledger.db>",
            ),
            verb(
                "--help-schema",
                "the options of the commands as data for other programs",
                "",
            ),
            verb("--version", "the version of this program", ""),
        ],
    ),
];

/// The page for `frankensim help all`.
pub(crate) fn all() -> String {
    let mut page = String::from(
        "Every command, with an example of each. Words in <angle brackets> are for you to fill in; the other \
         examples run as they stand from the root of the source tree.\n",
    );
    for (subject, verbs) in VERBS {
        let _ = write!(page, "\n{subject}\n");
        for verb in *verbs {
            let example = verb.example.replace('@', KITCHEN);
            let _ = writeln!(page, "  {:<25} {}", verb.name, verb.does);
            let _ = writeln!(
                page,
                "      {}",
                format!("frankensim {} {example}", verb.name).trim_end()
            );
        }
    }
    page.push_str("\n`frankensim <command> --help` gives the options of one command.\n");
    page
}

/// The lines of one command, for the commands without a page of their own.
pub(crate) fn of(command: &str) -> Option<String> {
    let mut page = String::new();
    let usage = match command {
        "layers" => Some(crate::layers_command::USAGE),
        "as-built" => Some(crate::as_built_command::USAGE),
        "part" => Some(crate::part_command::USAGE),
        "heat-deck" => Some(crate::heat_deck::USAGE),
        "static-deck" => Some(crate::static_deck::USAGE),
        "frequency-deck" => Some(crate::static_deck::frequency::USAGE),
        "sound" => Some(crate::sound_command::USAGE),
        "bore" => Some(crate::bore_command::USAGE),
        "modes" => Some(crate::modes_command::USAGE),
        _ => None,
    };
    if let Some(usage) = usage {
        let _ = writeln!(page, "{usage}\n");
    }
    for verb in VERBS.iter().flat_map(|(_, verbs)| verbs.iter()) {
        if verb.name.split(' ').next() == Some(command) {
            let example = verb.example.replace('@', KITCHEN);
            let _ = writeln!(page, "frankensim {}: {}", verb.name, verb.does);
            let line = format!("frankensim {} {example}", verb.name);
            let _ = writeln!(page, "    {}", line.trim_end());
        }
    }
    (!page.is_empty()).then_some(page)
}

/// What is wrong with a command line that no command accepts, and what to type instead.
pub(crate) fn mistaken(words: &[String]) -> (String, String) {
    let every = "`frankensim help all` lists every command";
    // `help slove` asks about `slove`.
    let words = match words {
        [help, asked @ ..] if help == "help" && !asked.is_empty() => asked,
        _ => words,
    };
    let Some(word) = words.first() else {
        return (
            "no command was given".to_owned(),
            format!("`frankensim run <file>` solves a file; {every}"),
        );
    };
    let two = words.get(1).map(|next| format!("{word} {next}"));
    let named = |name: &str| {
        let mut verbs = VERBS.iter().flat_map(|(_, verbs)| verbs.iter());
        verbs.find(|verb| verb.name == name)
    };
    let known = two.as_deref().and_then(named).or_else(|| named(word));
    if let Some(verb) = known {
        return (
            format!("`frankensim {}` does not take these arguments", verb.name),
            format!(
                "for example `frankensim {} {}`; {every}",
                verb.name,
                verb.example.replace('@', KITCHEN)
            ),
        );
    }
    if Path::new(word).is_file() {
        return (
            format!("`{word}` is a file, not a command"),
            format!("`frankensim run {word}` solves it"),
        );
    }
    (format!("`{word}` is not a command"), every.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_command_line_gets_a_line_to_type_instead() {
        let say = |line: &str| {
            let words: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            let (message, fix) = mistaken(&words);
            format!("{message}; {fix}")
        };
        assert!(say("").contains("frankensim run <file>"));
        assert!(say("report").contains("for example `frankensim report <run>`"));
        assert!(say("mesh export abc").contains("--format vtk"));
        assert!(say("surrogate query").contains("<input>=<value>"));
        assert!(say("surrogate").contains("compile <request.json>"));
        assert!(say("kitchen-rush").contains("kitchen_rush/mall_lunch.tickets.csv"));
        assert!(say("slove x.fsim").contains("`slove` is not a command"));
        assert!(say("help slove").contains("`slove` is not a command"));
        assert!(say("Cargo.toml").contains("`frankensim run Cargo.toml`"));
    }

    #[test]
    fn help_answers_for_one_command() {
        let ask = |line: &str| {
            let out = crate::run(line.split(' ').map(str::to_owned));
            assert_eq!(
                out.exit_code,
                crate::exit::SUCCESS,
                "{line}: {}",
                out.stderr
            );
            out.stdout
        };
        let new = ask("help new");
        assert!(new.contains("frankensim new heatsink <file>"), "{new}");
        assert_eq!(new, ask("new --help"));
        assert!(ask("help surrogate").contains("query"));
        assert!(ask("help run").starts_with("frankensim run <file>"));
        assert!(ask("help run").contains("examples/modes/plate.csv"));
        assert!(ask("as-built --help").contains("--unit"));
        assert!(ask("help modes").contains("--from"));
        assert!(ask("help layers").contains("--ledger"));
        assert_eq!(ask("help kitchen-run"), ask("kitchen-run --help"));
        for verb in VERBS.iter().flat_map(|(_, verbs)| verbs.iter()) {
            ask(&format!("help {}", verb.name.split(' ').next().unwrap()));
        }
        let unknown = crate::run(["help", "slove"].map(str::to_owned));
        assert_ne!(unknown.exit_code, crate::exit::SUCCESS);
    }

    #[test]
    fn a_wrong_option_is_answered_with_the_lines_of_its_command() {
        for (line, command) in [
            ("import a.fsim a.stl a.db --units m", "import"),
            ("solve a.fsim a.db --card x", "solve"),
            (
                "run ../../examples/assemblies/drum_strike.fsim a.db --card x",
                "run",
            ),
            ("study a.fsim a.db --budgets 3", "study"),
        ] {
            let out = crate::run(line.split(' ').map(str::to_owned));
            assert_eq!(out.exit_code, crate::exit::USAGE, "{line}: {}", out.stderr);
            assert!(
                out.stderr.contains(&format!("frankensim {command} ")),
                "{line}: {}",
                out.stderr
            );
            assert!(
                !out.stderr.contains("--help-schema"),
                "{line}: {}",
                out.stderr
            );
        }
    }

    /// A command that is added without a line on the help page is found here.
    #[test]
    fn every_command_has_a_line() {
        let source = include_str!("lib.rs");
        let listed: Vec<&str> = VERBS
            .iter()
            .flat_map(|(_, verbs)| verbs.iter())
            .map(|verb| verb.name.split(' ').next().unwrap())
            .collect();
        let mut seen = 0;
        for tail in source.split("verb == \"").skip(1) {
            let name = tail.split('"').next().unwrap();
            // `merge` only explains why there is no such command.
            assert!(
                matches!(name, "help" | "merge") || listed.contains(&name),
                "`{name}` is not on the page"
            );
            seen += 1;
        }
        assert!(seen > 15, "only {seen} commands were found in lib.rs");
        assert_eq!(
            listed
                .iter()
                .filter(|name| name.starts_with("kitchen-"))
                .count(),
            14
        );
    }

    #[test]
    fn the_first_page_is_short() {
        assert_eq!(
            SHORT
                .lines()
                .filter(|line| line.starts_with("  frankensim "))
                .count(),
            6
        );
        assert!(SHORT.lines().count() <= 20);
        assert!(
            SHORT
                .lines()
                .chain(RUN.lines())
                .all(|line| line.len() <= 115)
        );
    }
}
