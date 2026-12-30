//! A part described in a dozen lines, with the built program in an empty folder
//! (bead `frankensim-rc-1109-root-3gc12.29.66`).

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "../src/json_read.rs"]
mod json_read;
use json_read::JsonValue;

/// Standard output, standard error and the exit code.
struct Answer {
    code: i32,
    out: String,
    err: String,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn folder(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "frankensim-short-run-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn frankensim(folder: &Path, line: &str) -> Answer {
    let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(line.split_whitespace())
        .current_dir(folder)
        .env_remove("FRANKENSIM_LEDGER_DIR")
        .output()
        .unwrap();
    let answer = Answer {
        code: output.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&output.stdout).into_owned(),
        err: String::from_utf8_lossy(&output.stderr).into_owned(),
    };
    println!(
        "frankensim {line}\nexit {}\n{}{}",
        answer.code, answer.out, answer.err
    );
    answer
}

/// The hottest temperature [K] in the report file that a run leaves in `folder`.
fn hottest(folder: &Path, run: &str) -> f64 {
    let report = std::fs::read_to_string(folder.join(format!("{run}.report.json"))).unwrap();
    let row = &report[report.find("\"name\": \"temperature-max\"").unwrap()..];
    let value = &row[row.find("\"value\": ").unwrap() + 9..];
    value[..value.find([',', '}']).unwrap()].parse().unwrap()
}

fn run_id(answer: &Answer) -> String {
    let found = answer
        .out
        .lines()
        .find_map(|line| line.strip_prefix("run="));
    found
        .unwrap_or_else(|| panic!("no run in {}", answer.out))
        .to_owned()
}

/// The number after `label` in the output, for example the +0.52 of `half of it: +0.52 C`.
fn after(text: &str, section: &str, label: &str) -> f64 {
    let text = &text[text
        .find(section)
        .unwrap_or_else(|| panic!("no `{section}` in {text}"))..];
    let text = &text[text
        .find(label)
        .unwrap_or_else(|| panic!("no `{label}` in {text}"))
        + label.len()..];
    text.split_whitespace().next().unwrap().parse().unwrap()
}

/// `new`, `run` and `explain` in a folder that holds nothing else.
#[test]
fn a_new_heatsink_runs_as_it_is_and_says_what_it_assumed() {
    let folder = folder("new");
    assert_eq!(frankensim(&folder, "new heatsink mine.txt").code, 0);
    let solved = frankensim(&folder, "run mine.txt");
    assert_eq!(solved.code, 0);
    let run = run_id(&solved);
    let kelvin = hottest(&folder, &run);
    // Not the shipped heatsink, which stands in stronger air: its answer is 301.9957 K.
    assert!((kelvin - 301.9957).abs() > 1.0, "{kelvin}");
    assert!(
        solved
            .out
            .contains(&format!("the hottest point is {:.1} C", kelvin - 273.15))
    );
    // Three meshes were solved, so the answer is a yes and not an open question.
    assert!(solved.out.contains("below 75.0 C: yes, "));
    assert!(solved.out.contains("bottom 48.00 cm2, 3 W enter here"));
    assert!(folder.join("mine-full/faces.svg").is_file());

    // A stronger fan cools better, a leak takes air from the channels, and more cooled faces make the part cooler: by
    // several degrees here, which is why the faces the fan's air does not pass are not taken as cooled.
    assert!(solved.out.contains("the channels and the tips of the fins"));
    assert!(after(&solved.out, "fan pressure:", "half of it: ") > 0.0);
    assert!(after(&solved.out, "fan pressure:", "twice as much: ") < 0.0);
    assert!(after(&solved.out, "leak:", "half of it: ") < 0.0);
    assert!(after(&solved.out, "leak:", "twice as much: ") > 0.0);
    assert!(after(&solved.out, "the other faces:", "every face cooled alike: ") < -3.0);

    let explained = frankensim(&folder, &format!("explain {run}"));
    assert_eq!(explained.code, 0);
    // It repeats the decision and says what each error behind it is worth.
    assert!(explained.out.contains("at most 348.15 K: yes, "));
    assert!(explained.out.contains(" K from the physical model"));

    // With something between the two the answer is for the source: 3 W times 0.5 K/W above the same metal.
    let short = std::fs::read_to_string(folder.join("mine.txt")).unwrap();
    let short = format!("{short}  joint 0.5 K/W, 20 %\n");
    std::fs::write(folder.join("paste.txt"), short).unwrap();
    let solved = frankensim(&folder, "run paste.txt");
    assert_eq!(solved.code, 0);
    let metal = hottest(&folder, &run_id(&solved));
    assert!((metal - kelvin).abs() < 1e-3, "{metal} and {kelvin}");
    assert!(solved.out.contains(&format!(
        "the source reaches {:.1} C (the metal under it {:.1} C), and it has to stay below 75.0 C: yes, ",
        metal + 1.5 - 273.15,
        metal - 273.15
    )));
    assert!(solved.out.contains("worth up to 0.30 C in the answer"));
}

/// The short file that says what `examples/heatsink-fan/heatsink-fan.fsim` says, printed whole and solved on the mesh
/// of that example. The example names a card of 167 W/(m K), the short form one of 151 to 153 W/(m K) at these
/// temperatures: 301.995 710 K there, 0.0013 K more here. The example also names the law of a round pipe, which the
/// short form does not write for the flat gaps between fins, so that law is put into its file here.
#[test]
fn the_shipped_heatsink_in_a_dozen_lines_has_the_shipped_answer() {
    let folder = folder("shipped");
    std::fs::write(
        folder.join("shipped.txt"),
        "heatsink
  material aluminum 6061-T6
  base     80 x 60 x 5 mm
  fins     4, 6 mm thick, 20 mm high, 12 mm apart, 8 mm from the edge
  heat     3 W in the metal
  air      20 C, fan 2 L/s, 120 Pa, speed 70 %, leak 1 cm2
  insulated none
  room     20 to 40 C
  keep     hottest point below 80 C, 5 C to spare
",
    )
    .unwrap();
    let full = frankensim(&folder, "run shipped.txt --show-full");
    assert_eq!(full.code, 0);
    assert!(
        !folder.join("frankensim.db").exists(),
        "showing the full file solves nothing"
    );
    // The short form solves on three meshes; the example solves on one.
    let one_mesh = full
        .out
        .trim_end()
        .replace(":fidelity \"ladder\"", ":fidelity \"auto\"");
    assert_ne!(one_mesh, full.out.trim_end());
    let flat = "(rectangular-channel :card \"convection.rectangular-duct-laminar-cwt-combined-entry\" :aspect-ratio 0.6)";
    assert_eq!(one_mesh.matches(flat).count(), 1, "{one_mesh}");
    let one_mesh = one_mesh.replace(flat, "\"convection.circular-duct-hausen-developing\"");
    std::fs::write(folder.join("full.fsim"), one_mesh).unwrap();
    std::fs::copy(
        root().join("examples/heatsink-fan/heatsink.stl"),
        folder.join("shape.stl"),
    )
    .unwrap();
    std::fs::copy(
        root().join("examples/packs/aluminum-6061-t6-mil-hdbk-5j.fsmcdpk"),
        folder.join("aluminum-6061-t6-mil-hdbk-5j.fsmcdpk"),
    )
    .unwrap();
    let solved = frankensim(&folder, "run full.fsim");
    assert_eq!(solved.code, 0);
    let kelvin = hottest(&folder, &run_id(&solved));
    assert!((kelvin - 301.996_986_531_349).abs() < 1e-6, "{kelvin}");
}

#[test]
fn a_part_in_still_air_gets_a_verdict() {
    // The film coefficient follows the wall and the conductivity the temperature. Every error term of the answer is
    // there all the same, that of rounding too: without it the margin of some 28 C would decide nothing.
    let folder = folder("still");
    let part = "heatsink\n material aluminum 6061-T6\n base 80 x 60 x 5 mm\n fins 4, 6 mm thick, 20 mm high\n \
                heat 6 W under the base\n air 20 C, still\n keep hottest point below 100 C\n";
    std::fs::write(folder.join("part.txt"), part).unwrap();
    let solved = frankensim(&folder, "run part.txt");
    assert_eq!(solved.code, 0);
    assert!(
        solved.out.contains("has to stay below 100.0 C: yes, "),
        "{}",
        solved.out
    );
}

/// The half width of one error term in what `explain` prints of a run.
fn error_term(folder: &Path, run: &str, kind: &str) -> f64 {
    let explained = frankensim(folder, &format!("explain {run} frankensim.db"));
    let row = explained
        .out
        .lines()
        .find(|line| line.starts_with("budget_term ") && line.contains(&format!(" kind={kind} ")));
    let row = row.unwrap_or_else(|| panic!("no {kind} in {}", explained.out));
    let value = row.split(" value=").nth(1).unwrap();
    value.split(' ').next().unwrap().parse().unwrap()
}

/// Fins 4 mm apart warm each other's air. The metal is nearly as warm everywhere, so the answer follows from the heat, the
/// cooled area of 21.6 cm2 and the coefficient. The two laws give 5.0036 and 7.6235 W/(m2 K) by a second implementation, in
/// Python; the range goes a fifth beyond both.
#[test]
fn close_fins_in_still_air_get_an_answer_between_two_laws() {
    let folder = folder("close-fins");
    let part = "heatsink\n material aluminum 6061-T6\n base 20 x 20 x 4 mm\n fins 3, 4 mm thick, 10 mm high\n \
                heat 0.5 W under the base\n air 20 C, still\n keep hottest point below 85 C\n";
    std::fs::write(folder.join("part.txt"), part).unwrap();
    let solved = frankensim(&folder, "run part.txt");
    assert_eq!(solved.code, 0, "{}{}", solved.out, solved.err);
    let run = run_id(&solved);
    let (low, high) = (0.8 * 5.0036, 1.2 * 7.6235);
    let over = |film: f64| 0.5 / (film * 21.6e-4);
    let middle = over(0.5 * (low + high));
    let rise = hottest(&folder, &run) - 293.15;
    assert!((rise - middle).abs() < 0.2, "{rise} K, not {middle}");
    let error = error_term(&folder, &run, "model-form");
    let hotter = over(low) - middle;
    assert!((error - hotter).abs() < 0.2, "{error} K, not {hotter}");
    // At 78 C the part is still below its limit when it cools worst.
    for says in [
        "below 85.0 C: yes, ",
        "(Tari and Mehrtash, 2013)",
        "(Elenbaas, 1942)",
    ] {
        assert!(solved.out.contains(says), "no `{says}` in {}", solved.out);
    }
}

/// The same 1 W plate with an unstated film error, then three limits against a stated error.
#[test]
fn a_stated_error_of_the_coefficient_decides_the_answer() {
    let folder = folder("stated-error");
    let cases = root().join("examples/heatsink-fan/film");
    std::fs::copy(cases.join("box.stl"), folder.join("box.stl")).unwrap();
    let flux = 1.0 / (0.012 * 0.010);
    let over = |film: f64| flux * (0.006 / 20.0 + 1.0 / film);
    for (name, says) in [
        ("no-error-stated", "nobody measured the error of the model"),
        ("within-limit", "below 90.0 C: yes, "),
        ("uncertain", "not decided"),
        ("over-limit", "below 32.0 C: no, "),
    ] {
        let file = format!("{name}.txt");
        std::fs::copy(cases.join(&file), folder.join(&file)).unwrap();
        let solved = frankensim(&folder, &format!("run {file}"));
        assert_eq!(solved.code, 0, "{}", solved.err);
        assert!(solved.out.contains(says), "{name}: {}", solved.out);
        if name != "no-error-stated" {
            // Air that takes a tenth less heat away is the worse side.
            let worst = over(450.0) - over(500.0);
            let error = error_term(&folder, &run_id(&solved), "model-form");
            assert!((error - worst).abs() < 1e-3, "{error} K, not {worst}");
        }
    }
}

/// A box from the origin as a drawing file.
fn box_file([x, y, z]: [usize; 3]) -> String {
    let corner = |at: usize| [x * (at & 1), y * (at >> 1 & 1), z * (at >> 2)];
    let mut stl = String::from("solid box\n");
    for [a, b, c, d] in [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ] {
        for triangle in [[a, b, c], [a, c, d]] {
            stl += " facet normal 0 0 0\n  outer loop\n";
            for [x, y, z] in triangle.map(corner) {
                stl += &format!("   vertex {x} {y} {z}\n");
            }
            stl += "  endloop\n endfacet\n";
        }
    }
    stl += "endsolid box\n";
    stl
}

/// Drawings are in millimetres and the solver takes metres. Heated evenly from below and cooled on top, a box is a slab:
/// above the air, its bottom is as warm as the flux makes the metal's thickness and the film.
#[test]
fn a_part_of_one_s_own_in_millimetres_gets_the_exact_temperature_of_a_slab() {
    let folder = folder("millimetres");
    std::fs::write(folder.join("box.stl"), box_file([12, 10, 6])).unwrap();
    let part = "heatsink\n material test metal, 20 W/(m K), 1 %\n shape box.stl, mm\n heat 1 W on the bottom\n \
                air 20 C, 500 W/m2K\n insulated sides, ends\n keep hottest point below 90 C\n";
    std::fs::write(folder.join("part.txt"), part).unwrap();
    let solved = frankensim(&folder, "run part.txt");
    assert_eq!(solved.code, 0);
    let exact = 293.15 + 1.0 / (0.012 * 0.010) * (0.006 / 20.0 + 1.0 / 500.0);
    let hottest = hottest(&folder, &run_id(&solved));
    assert!((hottest - exact).abs() < 1e-3, "{hottest} K, not {exact} K");
}

/// The conduction receipt of a short file's full file, run after `old` in it is replaced by `new`.
fn receipt_with(folder: &Path, name: &str, old: &str, new: &str) -> JsonValue {
    assert_eq!(frankensim(folder, &format!("run {name}.txt .")).code, 3);
    let full = folder.join(format!("{name}-full"));
    let file = full.join(format!("{name}.fsim"));
    let written = std::fs::read_to_string(&file).unwrap();
    let changed = written.replace(old, new);
    assert_ne!(changed, written);
    std::fs::write(&file, changed).unwrap();
    let solved = frankensim(&full, &format!("run {name}.fsim runs.db"));
    assert_eq!(solved.code, 0, "{}", solved.err);
    let explained = frankensim(&full, &format!("explain {} runs.db", run_id(&solved)));
    let stage = explained
        .out
        .lines()
        .find(|line| line.starts_with("stage=conduction "));
    let hash = stage.unwrap().split("receipt=").nth(1).unwrap();
    let ledger = fs_ledger::Ledger::open(full.join("runs.db").to_str().unwrap()).unwrap();
    let receipt = ledger.get_artifact(&fs_blake3::ContentHash::from_hex(hash).unwrap());
    JsonValue::parse(&String::from_utf8(receipt.unwrap().unwrap()).unwrap()).unwrap()
}

/// The guaranteed range holds the exact hottest temperature and is less than 2 K wide.
fn range_around(receipt: &JsonValue, exact: f64) -> &JsonValue {
    let range = receipt.get("hottest_point").unwrap();
    assert_eq!(range.str_field("status"), Some("bounded"), "{range:?}");
    let [lower, upper] = ["lower", "upper"].map(|key| range.f64_field(key).unwrap());
    assert!(lower < exact && exact < upper, "{exact}: {range:?}");
    assert!(upper - lower < 2.0, "{range:?}");
    range
}

/// A wide plate got no guaranteed range: the averaging points stood in its corners, too far from its middle, and a conductivity
/// that varies with temperature was refused. Heated evenly from below, both plates have an exact answer.
#[test]
fn a_wide_plate_gets_a_guaranteed_range_from_an_earlier_mesh() {
    let folder = folder("plate");
    std::fs::write(folder.join("plate.stl"), box_file([80, 60, 5])).unwrap();
    // 48 W on 80 x 60 mm are 1e4 W/m2: 20 K in the film and int k dT = 50 W/m in the metal. The card of the aluminum has
    // 152.4 W/(m K) at 300 K and 155.7 at 325 K, so 154.136 at the cooled side and 0.132 more for each kelvin.
    for (name, metal, inside) in [
        ("stated", "test metal, 160 W/(m K), 1 %", 0.3125),
        ("aluminum", "aluminum 6061-T6", 0.32434),
    ] {
        let part = format!(
            "heatsink\n material {metal}\n shape plate.stl, mm\n heat 48 W on the bottom\n air 20 C, 500 W/m2K\n \
             insulated sides, ends\n keep hottest point below 90 C\n"
        );
        std::fs::write(folder.join(format!("{name}.txt")), part).unwrap();
        // Half of this is too little for the proof on the last of the three meshes.
        let receipt = receipt_with(
            &folder,
            name,
            ":memory-bytes 2147483648",
            ":memory-bytes 16777216",
        );
        let range = range_around(&receipt, 293.15 + 20.0 + inside);
        let published = receipt.path(&["mesh", "elements"]).unwrap();
        assert!(range.f64_field("cells") < published.as_f64(), "{range:?}");
        assert_eq!(
            range.get("varying_conductivity").is_some(),
            name == "aluminum"
        );
    }
}

/// The film of still air follows the wall, so a part without a fan got no guaranteed range. But all its heat leaves through
/// the cooled top, and that settles the mean temperature there, and the film with it, before any wall field is known.
#[test]
fn a_plate_in_still_air_gets_a_guaranteed_range() {
    let folder = folder("still-plate");
    std::fs::write(folder.join("plate.stl"), box_file([80, 60, 5])).unwrap();
    let part = "heatsink\n material test metal, 20 W/(m K), 1 %\n shape plate.stl, mm\n heat 0.5 W on the bottom\n \
                air 20 C, 5 W/m2K\n insulated sides, ends\n keep hottest point below 90 C\n";
    std::fs::write(folder.join("plate.txt"), part).unwrap();
    // The short form asks for fins with still air, the full file does not.
    let receipt = receipt_with(
        &folder,
        "plate",
        "(convection :target \"body\" :coefficient 5.0kg·s^-3·K^-1 :reference-temperature 293.15K)",
        "(natural-convection :target \"body\" :characteristic-length 0.06m :ambient-temperature 293.15K \
         :correlation \"convection.churchill-chu-vertical-plate\")",
    );
    // 0.5 W on 80 x 60 mm are 104.17 W/m2. Churchill and Chu's law, solved by itself for a plate 60 mm high, carries that
    // away at a rise of 18.632314 K; 5 mm of the metal add 104.17 x 0.005 / 20 K.
    range_around(&receipt, 293.15 + 18.632_314 + 0.026_042);
}

/// Far from its small source the plastic is as cold as the air, and on a coarse mesh a corner comes out a little colder.
/// The run stopped there, at the lower end of the material's range, and called the part too hot.
#[test]
fn a_small_source_on_a_poor_conductor_gets_an_answer() {
    let folder = folder("poor-conductor");
    let part = "heatsink\n material plastic, 0.5 W/(m K), 1 %\n base 9 x 6 x 5 mm\n \
                fins 2, 3 mm thick, 3 mm high\n heat 0.05 W on 3 x 3 mm under the base\n \
                air 20 C, 500 W/(m^2 K)\n surface black painted\n keep hottest point below 400 C\n";
    std::fs::write(folder.join("part.txt"), part).unwrap();
    let solved = frankensim(&folder, "run part.txt");
    assert_eq!(solved.code, 0);
    let rise = hottest(&folder, &run_id(&solved)) - 293.15;
    // All the heat straight up through 8 mm above the source and off its 3 x 3 mm would be the worst case.
    let column = 0.05 / (0.003 * 0.003) * (0.008 / 0.5 + 1.0 / 500.0);
    assert!(rise > 1.0 && rise < column, "{rise} K, column {column} K");
}

/// Two halves of the bottom with half the heat each are the whole bottom, on another mesh. Both in the middle, where a
/// source without a place sits, they would share a face and be refused.
#[test]
fn two_sources_heat_a_part_together() {
    let folder = folder("sources");
    let rise = |name: &str, heat: &str| {
        let part = format!(
            "heatsink\n material test metal, 20 W/(m K), 1 %\n base 12 x 10 x 4 mm\n \
             fins 2, 3 mm thick, 4 mm high\n {heat}\n air 20 C, 500 W/m2K\n insulated none\n \
             keep hottest point below 200 C\n"
        );
        std::fs::write(folder.join(format!("{name}.txt")), part).unwrap();
        let solved = frankensim(&folder, &format!("run {name}.txt"));
        assert_eq!(solved.code, 0);
        hottest(&folder, &run_id(&solved)) - 293.15
    };
    let whole = rise("whole", "heat 2 W under the base");
    let halves = rise(
        "halves",
        "heat 1 W on 6 x 10 mm at 3 x 5 mm\n heat 1 W on 6 x 10 mm at 9 x 5 mm",
    );
    assert!(
        (halves / whole - 1.0).abs() < 0.01,
        "{halves} K, not {whole} K"
    );
}

/// The first subdivision of this part's mesh cuts an element to 0.9 degrees, and the run was refused although its first mesh had an
/// answer. The mesh without the points added for shape is no better here (0.6 degrees), so the first mesh gives the answer alone.
#[test]
fn a_thin_element_in_the_second_mesh_does_not_take_the_answer_away() {
    let folder = folder("thin");
    let part = "heatsink\n material test metal, 20 W/(m K), 1 %\n base 20 x 12 x 3 mm\n fins 3, 2 mm thick, 4 mm high\n \
                heat 1 W on 3 x 3 mm at 3 x 5 mm\n heat 1 W on 2 x 2 mm at 9 x 5 mm\n air 20 C, 500 W/m2K\n \
                insulated none\n keep hottest point below 200 C\n";
    std::fs::write(folder.join("part.txt"), part).unwrap();
    let solved = frankensim(&folder, "run part.txt");
    assert_eq!(solved.code, 0, "{}", solved.err);
    // Finite volumes on an aligned grid put the hottest point 17.7 K above the air (18.10 K with cells of 0.5 mm, 17.81 K with
    // 0.25 mm). One coarse mesh falls short of that, so the range that is proven for the answer has to hold it.
    let run = run_id(&solved);
    let rise = hottest(&folder, &run) - 293.15;
    assert!(rise > 12.0 && rise < 17.7, "{rise} K");
    let explained = frankensim(&folder, &format!("explain {run}"));
    let range = explained.out.split("guaranteed between ").nth(1).unwrap();
    let ends: Vec<f64> = range
        .split_whitespace()
        .filter_map(|word| word.parse().ok())
        .take(2)
        .collect();
    assert!(
        ends[0] - 293.15 < 17.7 && 17.7 < ends[1] - 293.15,
        "{ends:?}"
    );
}

/// The guide's part with two chips. The points added to its first mesh for better shapes leave an element that the first subdivision
/// cuts to 0.3 degrees, and the run was refused. The mesh without them starts the ladder, and its subdivision is solved as well.
#[test]
fn a_ladder_starts_from_a_mesh_that_can_be_subdivided() {
    let folder = folder("two-chips");
    let part = "heatsink\n material aluminum 6061-T6\n base 80 x 60 x 5 mm\n fins 4, 6 mm thick, 20 mm high\n \
                heat 10 W on 12 x 12 mm at 20 x 30 mm\n heat 5 W on 8 x 8 mm at 60 x 30 mm\n \
                air 20 C, fan 2 L/s\n keep hottest point below 75 C\n";
    std::fs::write(folder.join("two.txt"), part).unwrap();
    // A folder is no ledger: the full files are written and nothing is solved.
    assert_eq!(frankensim(&folder, "run two.txt .").code, 3);
    let file = folder.join("two-full/two.fsim");
    let full = std::fs::read_to_string(&file).unwrap();
    // Too little memory for a third mesh, which takes minutes.
    let small = full.replace(":memory-bytes 2147483648", ":memory-bytes 33554432");
    assert_ne!(small, full);
    std::fs::write(&file, small).unwrap();
    let solved = frankensim(&folder.join("two-full"), "run two.fsim");
    assert_eq!(solved.code, 0, "{}", solved.err);
    let field = folder.join(format!("two-full/{}.field.vtu", run_id(&solved)));
    let field = std::fs::read_to_string(field).unwrap();
    let cells = field.split("NumberOfCells=\"").nth(1).unwrap();
    let cells: usize = cells[..cells.find('"').unwrap()].parse().unwrap();
    assert!(
        cells > 20_000,
        "one mesh alone was solved, of {cells} elements"
    );
}

/// Some 11 C over its limit, this part was refused, because the card of its surface ended at that limit.
#[test]
fn a_part_far_over_its_limit_is_told_so() {
    let folder = folder("over");
    let part = "heatsink\n material aluminum 6061-T6\n base 80 x 60 x 5 mm\n fins 4, 6 mm thick, 20 mm high\n \
                heat 6 W under the base\n air 20 C, 8 W/m2K\n surface black anodized\n \
                keep hottest point below 40 C\n";
    std::fs::write(folder.join("part.txt"), part).unwrap();
    let solved = frankensim(&folder, "run part.txt");
    assert_eq!(solved.code, 0, "{}", solved.err);
    let answer = solved.out.split("has to stay below 40.0 C: ").nth(1);
    let answer = answer.unwrap_or_else(|| panic!("no answer: {}", solved.out));
    assert!(
        answer.starts_with("no, it is ") || answer.starts_with("not decided, it is "),
        "{answer}"
    );
}

/// A card that holds under conditions: they are written into the full file, and the solver takes the card's own curve.
#[test]
fn a_better_conductor_is_cooler_and_its_card_s_conditions_are_said() {
    let mut hot = Vec::new();
    for (name, metal) in [
        ("steel", "stainless 316"),
        ("own", "cast iron, 50 W/(m K), 10 %"),
        ("alloy", "aluminum 6061-T6"),
        ("copper", "copper"),
    ] {
        let folder = folder(name);
        let part = format!(
            "heatsink\n material {metal}\n base 80 x 60 x 5 mm\n fins 4, 6 mm thick, 20 mm high\n \
             heat 10 W under the base\n air 20 C, 25 W/m2K\n keep hottest point below 100 C\n"
        );
        std::fs::write(folder.join("part.txt"), part).unwrap();
        let solved = frankensim(&folder, "run part.txt");
        assert_eq!(solved.code, 0);
        let full = std::fs::read_to_string(folder.join("part-full/part.fsim")).unwrap();
        let conditions = ":query-at (source-pressure-known 0.0 source_phase_liquid 0.0)";
        assert_eq!(full.contains(conditions), name == "copper", "{full}");
        if name == "copper" {
            assert!(solved.out.contains("source_phase_liquid = 0.0"));
            // Without them the same card is refused, with the text to put back.
            let bare = full.replace(&format!(" {conditions}"), "");
            assert_ne!(bare, full);
            std::fs::write(folder.join("part-full/bare.fsim"), bare).unwrap();
            let refused = frankensim(&folder.join("part-full"), "run bare.fsim");
            assert_ne!(refused.code, 0);
            assert!(refused.err.contains(conditions), "{}", refused.err);
        }
        hot.push(hottest(&folder, &run_id(&solved)));
    }
    // 10 W leave through the cooled faces at 25 W/(m2 K): 14 cm2 of the edges, 33.6 between the fins and 120 of the
    // fins. Their mean is that much warmer than the air whatever the metal, and the hottest point is warmer than the
    // mean, the more so the worse the metal conducts.
    let mean = 293.15 + 10.0 / (25.0 * 167.6e-4);
    // The reader's own 50 W/(m K) lies between stainless steel and the alloy, and so does its temperature.
    assert!(
        hot.is_sorted_by(|a, b| a > b) && hot[3] > mean,
        "{hot:?}, mean {mean}"
    );
}

/// The heat [W] that the first requirement of a finished assembly run is about.
fn heat(folder: &Path, run: &str) -> f64 {
    let explained = frankensim(folder, &format!("--json explain {run}"));
    assert_eq!(explained.code, 0);
    let row = &explained.out[explained.out.find("\"requirements\":[").unwrap()..];
    let value = &row[row.find("\"nominal\":").unwrap() + 10..];
    value[..value.find([',', '}']).unwrap()].parse().unwrap()
}

#[test]
fn a_new_slab_runs_as_it_is_and_the_shipped_slab_has_the_shipped_answer() {
    let folder = folder("slab");
    assert_eq!(frankensim(&folder, "new slab board.txt").code, 0);
    let solved = frankensim(&folder, "run board.txt");
    assert_eq!(solved.code, 0);
    // The card's line at 24 C and 41 kg/m3 is 0.0335 W/(m K); 0.24 m2, 20 mm and 20 K make 8.05 W of it.
    assert!((heat(&folder, &run_id(&solved)) - 8.0505).abs() < 1e-3);
    for says in [
        "the heat that passes is 8.05 W, and it has to stay below 10.0 W: yes, 1.95 W are left",
        "warm side 2400.00 cm2, held at 34.0 C",
        "conductivity of the slab: eps-nist-srm1453-2013",
        "temperature-difference = 20.0K",
    ] {
        assert!(solved.out.contains(says), "no `{says}`");
    }
    // Everything the budget is asked about has a worth in watts.
    assert!(!solved.out.contains("the run did not measure"));
    // The progress records are for programs; a reader's screen has none of them.
    assert!(!solved.err.contains("assembly-progress"), "{}", solved.err);
    // The answer stands last, and the command under it runs as it is printed.
    let (record, last) = solved.out.split_once("\nanswer\n").unwrap();
    assert!(!record.contains("_hash="), "{record}");
    assert_eq!(last.lines().count(), 2, "{last}");
    let (_, more) = last.split_once("frankensim explain ").unwrap();
    assert_eq!(
        frankensim(&folder, &format!("explain {}", more.trim())).code,
        0
    );
    assert!(folder.join("board-full/faces.svg").is_file());
    // The same file a second time finds the run already in the ledger, and still answers.
    let again = frankensim(&folder, "run board.txt");
    assert_eq!(again.code, 0);
    assert_eq!(run_id(&again), run_id(&solved));
    assert!(again.out.contains("the heat that passes is 8.05 W"));
    assert!((heat(&folder, &run_id(&again)) - 8.0505).abs() < 1e-3);

    std::fs::write(
        folder.join("srm1453.txt"),
        "slab
  material  eps nist srm1453
  with      bulk-density 41 kg/m3
  size      250 x 250 x 13.43 mm
  warm side 34 C
  cold side 14 C
  keep      heat below 3.35 W
",
    )
    .unwrap();
    let short = frankensim(&folder, "run srm1453.txt");
    assert_eq!(short.code, 0);
    let shipped = root().join("examples/assemblies/srm1453_slab.fsim");
    let shipped = frankensim(
        &folder,
        &format!("run {} --analysis stationary", shipped.display()),
    );
    assert_eq!(shipped.code, 0);
    let (short, shipped) = (
        heat(&folder, &run_id(&short)),
        heat(&folder, &run_id(&shipped)),
    );
    assert!((short - shipped).abs() < 1e-12, "{short} {shipped}");
}

/// The value [W or K] that a finished run of `layers` has for `name`.
fn layered(folder: &Path, run: &str, name: &str) -> f64 {
    let explained = frankensim(folder, &format!("--json explain {run}"));
    assert_eq!(explained.code, 0);
    let explained = JsonValue::parse(&explained.out).unwrap();
    let rows = explained
        .path(&["result", "qois"])
        .and_then(JsonValue::as_array)
        .unwrap();
    let row = rows
        .iter()
        .find(|row| row.str_field("name") == Some(name))
        .unwrap();
    row.f64_field("value").unwrap()
}

#[test]
fn a_new_wall_and_a_new_pipe_run_as_they_are_and_keep_their_run() {
    let folder = folder("layers");
    for (kind, answer) in [
        ("wall", "the heat that passes is "),
        ("pipe", "the heat that passes is "),
    ] {
        assert_eq!(
            frankensim(&folder, &format!("new {kind} my-{kind}.txt")).code,
            0
        );
        let solved = frankensim(&folder, &format!("run my-{kind}.txt"));
        assert_eq!(solved.code, 0);
        assert!(solved.out.contains(answer), "{}", solved.out);
        assert!(solved.out.contains("the answer is yes"), "{}", solved.out);
        assert!(
            !solved.out.contains("the run did not measure"),
            "{}",
            solved.out
        );
        assert!(!solved.err.contains("ledger_"), "{}", solved.err);
        let explained = frankensim(&folder, &format!("explain {}", run_id(&solved)));
        assert_eq!(explained.code, 0);
        assert!(explained.out.contains("indeterminate"), "{}", explained.out);
        assert!(folder.join(format!("my-{kind}-full/faces.svg")).is_file());
        // The full file is solved by the same name as the short one.
        let full = frankensim(&folder, &format!("run my-{kind}-full/my-{kind}.json"));
        assert_eq!(full.code, 0);
    }
}

/// G1: the ten square metres of `src/layers_command.rs`, whose resistances add up to 2.6446 m2 K/W by hand.
#[test]
fn a_wall_of_known_layers_is_decided_and_its_run_has_the_exact_heat() {
    let folder = folder("known-layers");
    let wall = "wall
  size     4 x 2.5 m
  inside   air 20 C
  layer    12.5 mm plasterboard, 0.25 W/(m K), 10 %
  layer    80 mm foam, 0.035 W/(m K), 10 %
  layer    100 mm brick, 0.72 W/(m K), 10 %
  outside  air -5 C
  keep     inside above 12.6 C
";
    std::fs::write(folder.join("house.txt"), wall).unwrap();
    let solved = frankensim(&folder, "run house.txt");
    assert_eq!(solved.code, 0);
    assert!(
        solved.out.contains(
            "the inner side is 18.8 C, and it has to stay above 12.6 C: yes, 6.2 C are left"
        ),
        "{}",
        solved.out
    );
    let run = run_id(&solved);
    let resistance = 0.13 + 0.0125 / 0.25 + 0.08 / 0.035 + 0.1 / 0.72 + 0.04;
    let heat = 250.0 / resistance;
    assert!((layered(&folder, &run, "heat") - heat).abs() < 1e-5);
    let inner = 293.15 - 0.13 * heat / 10.0;
    assert!((layered(&folder, &run, "inner-face") - inner).abs() < 1e-6);
    // As data the run is named, and the answer is the same.
    let data = frankensim(&folder, "--json run house.txt");
    assert_eq!(data.code, 0);
    let data = JsonValue::parse(&data.out).unwrap();
    assert!(data.path(&["ledger", "run_id"]).is_some());
    let answer = data
        .path(&["short_file", "answer"])
        .and_then(JsonValue::as_str)
        .unwrap();
    assert!(answer.contains("yes, 6.2 C are left"), "{answer}");
}

/// G1: 95 W without its studs, 133 W with them: the middle of the two limits worked out by hand.
#[test]
fn studs_in_a_wall_are_counted_and_the_answer_names_both_limits() {
    let folder = folder("studs");
    let wall = "wall
  size     4 x 2.5 m
  inside   air 20 C
  layer    12.5 mm plasterboard, 0.25 W/(m K), 10 %
  layer    80 mm foam, 0.035 W/(m K), 10 %
  studs    23 % wood, 0.12 W/(m K), 10 %
  layer    100 mm brick, 0.72 W/(m K), 10 %
  outside  air -5 C
  keep     heat below 175 W
";
    std::fs::write(folder.join("house.txt"), wall).unwrap();
    let solved = frankensim(&folder, "run house.txt");
    assert_eq!(solved.code, 0);
    for says in [
        "the heat that passes is 133 W, and it has to stay below 175 W: yes",
        "and from 0.5154 to 0.5478 by the way it takes around the studs",
        "the studs alone, over 23.0 % of the wall",
    ] {
        assert!(solved.out.contains(says), "no `{says}` in {}", solved.out);
    }
    let rest = 0.13 + 0.0125 / 0.25 + 0.1 / 0.72 + 0.04;
    let least = 0.77 / (rest + 0.08 / 0.035) + 0.23 / (rest + 0.08 / 0.12);
    let most = 1.0 / (rest + 0.08 / (0.77 * 0.035 + 0.23 * 0.12));
    let heat = 250.0 * f64::midpoint(least, most);
    assert!((layered(&folder, &run_id(&solved), "heat") - heat).abs() < 1e-5);
    // The full file says the same without the short one.
    let full = frankensim(&folder, "run house-full/house.json");
    assert_eq!(full.code, 0);
}

/// A material without a card: the reader's own number gives the heat that the hand calculation gives.
#[test]
fn a_slab_of_a_material_without_a_card_runs_with_the_reader_s_own_conductivity() {
    let folder = folder("own-number");
    let wall = "slab\n material brick, 0.72 W/(m K)\n size 1000 x 1000 x 100 mm\n warm side 20 C\n \
                cold side 0 C\n keep heat below 200 W\n";
    std::fs::write(folder.join("wall.txt"), wall).unwrap();
    let solved = frankensim(&folder, "run wall.txt");
    assert_eq!(solved.code, 0);
    // 0.72 W/(m K) x 1 m2 / 0.1 m x 20 K.
    assert!((heat(&folder, &run_id(&solved)) - 144.0).abs() < 1e-6);
    for says in [
        "brick/stated/short file rev 0 at 0.7200 W/(m K)",
        "the heat that passes is 144 W",
        "if that is no more than the 14.4 W assumed above, the answer is yes",
    ] {
        assert!(solved.out.contains(says), "no `{says}`");
    }
    std::fs::write(folder.join("bare.txt"), wall.replace(", 0.72 W/(m K)", "")).unwrap();
    let refused = frankensim(&folder, "run bare.txt");
    assert_ne!(refused.code, 0);
    assert!(
        refused
            .err
            .contains("or give its conductivity: `material brick, 0.72 W/(m K), 10 %`")
    );
}

#[test]
fn a_new_bracket_runs_as_it_is_and_bends_further_than_the_whole_plate() {
    let folder = folder("bracket");
    assert_eq!(frankensim(&folder, "new bracket arm.txt").code, 0);
    let solved = frankensim(&folder, "run arm.txt");
    assert_eq!(solved.code, 0);
    for says in [
        "middle of the right side 1.50 cm2, 2000 N straight down",
        "72.4 GPa and a Poisson ratio of 0.33",
        "not decided",
        "whether it breaks: not looked at",
    ] {
        assert!(solved.out.contains(says), "no `{says}`");
    }
    let bend = after(&solved.out, "answer", "gives way by ");
    // The whole plate as a beam of 100 x 6 mm: F L^3 / (3 E I) in bending and 6 F L / (5 G A) in shear.
    let (force, side, thick, modulus) = (2e3, 0.1_f64, 6e-3, 72.4e9);
    let shear = modulus / (2.0 * 1.33);
    let bending = force * side.powi(3) / (3.0 * modulus * thick * side.powi(3) / 12.0);
    let whole = (bending + 1.2 * force * side / (shear * thick * side)) * 1e3;
    assert!(
        whole < bend && bend < 6.0 * whole,
        "the bracket {bend} mm, the whole plate {whole} mm"
    );
    // A study that also computes a lower limit names the best that any shape can do.
    if solved.out.contains("no other shape") {
        let best = after(&solved.out, "answer", "gives way by less than ");
        assert!(0.0 < best && best <= bend, "{best} {bend}");
    }
    assert!(folder.join("arm-full/faces.svg").is_file());
    let shape = frankensim(&folder, &format!("report {}", run_id(&solved)));
    assert_eq!(shape.code, 0);
    assert!(shape.out.contains("report_html="));
}

#[test]
fn a_new_kitchen_runs_as_it_is_and_its_bill_is_the_hand_calculated_one() {
    let folder = folder("kitchen");
    assert_eq!(frankensim(&folder, "new kitchen diner.txt").code, 0);
    let solved = frankensim(&folder, "run diner.txt");
    assert_eq!(solved.code, 0);
    // 26 days of 7 hours at 25 % and 4 at 60 %; the cold ones at 40 % through all 730 hours of a mean month.
    let cooking = 26.0 * (7.0 * 0.25 + 4.0 * 0.6);
    let cold = (0.68 + 0.74 + 1.45) * 0.4;
    let therms = (35.2 + 26.4 + 61.5) * cooking * 3.6 / 105.505_585;
    let kwh = (18.9 + 12.5) * cooking + cold * 730.0;
    let peak = (18.9 + 12.5) * 0.6 + cold;
    let bill = therms * 1.35 + kwh * 0.14 + peak * 18.0;
    let said = after(&solved.out, "answer", "the month's bill is ");
    assert!((said - bill).abs() < 1.0, "{said} $, by hand {bill} $");
    for says in [
        "4 10-Pan Full-Size Electric Combination Oven on Stand: 847 x 776 mm, 18.90 kW at 208 V three-phase, breaker 70 A",
        "nobody measured how hard the appliances run",
        "connected in all: 123.1 kW of gas and 34.3 kW of electricity",
    ] {
        assert!(solved.out.contains(says), "no `{says}`");
    }
    // At their rated power through all 11 hours, and the cold ones through the whole month, they cannot make more.
    let therms = (35.2 + 26.4 + 61.5) * 26.0 * 11.0 * 3.6 / 105.505_585;
    let kwh = (18.9 + 12.5) * 26.0 * 11.0 + cold / 0.4 * 730.0;
    let most = therms * 1.35 + kwh * 0.14 + (18.9 + 12.5 + cold / 0.4) * 18.0;
    let said_most = after(&solved.out, "answer", "they would make ");
    assert!(
        (said_most - most).abs() < 1.0,
        "{said_most} $, by hand {most} $"
    );
    // Shares, and nothing else, make the bill: half of them make half of it.
    let less = after(&solved.out, "how hard they run:", "half of it: ");
    assert!((less + bill / 2.0).abs() < 1.0, "{less} $");
    assert!(
        after(
            &solved.out,
            "when they are switched on:",
            "on an hour earlier: "
        ) > 0.0
    );
    assert!(folder.join("diner-full/faces.svg").is_file());
    let (_, report) = solved
        .out
        .split_once("the figures behind it: ")
        .expect("where the figures are");
    let report = folder.join(report.lines().next().unwrap());
    assert!(report.is_file(), "{}", report.display());
    let as_json = frankensim(&folder, "--json run diner.txt");
    assert_eq!(as_json.code, 0);
    assert!(as_json.out.contains("\"answer\":\"the month's bill is "));
    // The same kitchen, used less: `compare` puts the two bills side by side.
    let text = std::fs::read_to_string(folder.join("diner.txt")).unwrap();
    let text = format!("{text}\n  runs 10 %, busy 20 %\n");
    std::fs::write(folder.join("quiet.txt"), text).unwrap();
    let quiet = frankensim(&folder, "run quiet.txt");
    assert_eq!(quiet.code, 0, "{}", quiet.err);
    assert!(
        quiet
            .out
            .contains("the bill uses assumptions for the power shares missing from `runs`")
    );
    let run_of = |text: &str| -> String {
        let run = text.lines().find_map(|line| line.strip_prefix("run="));
        run.unwrap_or_else(|| panic!("no run: {text}")).to_owned()
    };
    let compared = frankensim(
        &folder,
        &format!("compare {} {}", run_of(&solved.out), run_of(&quiet.out)),
    );
    assert_eq!(compared.code, 0, "{}", compared.err);
    let bills = compared
        .out
        .lines()
        .find_map(|line| line.strip_prefix("bill.month.total_cost="));
    let bills = bills.unwrap_or_else(|| panic!("no bill: {}", compared.out));
    let number = |text: &str| -> f64 { text.split(' ').next().unwrap().parse().unwrap() };
    let (first, second) = bills.split_once(" -> ").unwrap();
    assert!((number(first) - said).abs() < 1.0, "{bills}");
    assert!(
        compared
            .out
            .contains("\nresult\n  the month's bill goes from ")
    );
    let less = after(&quiet.out, "answer", "the month's bill is ");
    assert!(
        less < said && (number(second) - less).abs() < 1.0,
        "{bills}"
    );
    // The full file alone says the same bill, what the kitchen needs, and what nobody computed.
    let full = frankensim(&folder, "run diner-full/diner.json");
    assert_eq!(full.code, 0);
    let total = after(&full.out, "result", "the month's bill is ");
    assert!((total - said).abs() < 1.0, "{total} $, not {said} $");
    for says in [
        "all electric appliances together are rated at 34.27 kW",
        "gas line `gas`: burners of 123.1 kW on a line for 123.1 kW",
        "the checks that ran found nothing wrong: the plan, the circuits, the gas lines, the hoods",
        "not computed: staff motion",
        "every value: ",
    ] {
        assert!(full.out.contains(says), "no `{says}`");
    }

    // A griddle that stands outside the hood is found.
    let text = std::fs::read_to_string(folder.join("diner.txt")).unwrap();
    let moved = text
        .replace("36 in heavy flat-top griddle, ", "")
        .replace(
            "elsewhere    ",
            "elsewhere    36 in heavy flat-top griddle, ",
        )
        .replace("two-door stainless reach-in, ", "");
    assert_ne!(moved, text);
    std::fs::write(folder.join("moved.txt"), moved).unwrap();
    let solved = frankensim(&folder, "run moved.txt");
    assert_eq!(solved.code, 0);
    assert!(
        solved
            .out
            .contains("needs a grease hood and stands under none")
    );
}

#[test]
fn a_mistake_is_answered_with_its_line_and_nothing_is_written() {
    let folder = folder("wrong");
    std::fs::write(
        folder.join("wrong.txt"),
        "heatsink\n material aluminum 6061-T6\n base 80 x 60 x 5 mm\n fins 20, 6 mm thick, 20 mm high\n \
         heat 3 W under the base\n air 20 C, fan 2 L/s\n keep hottest point below 75 C\n",
    )
    .unwrap();
    for verb in ["run", "validate"] {
        let answer = frankensim(&folder, &format!("{verb} wrong.txt"));
        assert_ne!(answer.code, 0);
        for says in [
            "cli-short-file",
            "line 4 of `wrong.txt`",
            "20 fins of 6.00 mm",
            "fewer or thinner fins",
        ] {
            assert!(answer.err.contains(says), "no `{says}` in {}", answer.err);
        }
    }
    let names: Vec<_> = std::fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, ["wrong.txt"]);
}
