//! A supplier's number, typed into a small folder, becomes a card that the
//! program finds by name and computes with.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const MANIFEST: &str =
    include_str!("../../../examples/material-discovery/supplier-alloy/manifest.tsv");
const PROPERTIES: &str =
    include_str!("../../../examples/material-discovery/supplier-alloy/properties.tsv");
const ALUMINUM: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");

fn scratch() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "fs-cli-material-cards-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path).unwrap();
    path.canonicalize().unwrap()
}

/// Runs the program in `folder`: its exit code and all it printed.
fn frankensim(folder: &Path, words: &[&str]) -> (i32, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .current_dir(folder)
        .env_remove("FRANKENSIM_LEDGER_DIR")
        .arg("--json")
        .args(words)
        .output()
        .unwrap();
    let mut text = String::from_utf8(output.stdout).unwrap();
    text.push_str(&String::from_utf8(output.stderr).unwrap());
    (output.status.code().unwrap(), text)
}

fn source(folder: &Path, manifest: &str, properties: &str) {
    std::fs::create_dir_all(folder).unwrap();
    std::fs::write(folder.join("manifest.tsv"), manifest).unwrap();
    std::fs::write(folder.join("properties.tsv"), properties).unwrap();
}

/// The text after the first `"key":"` up to the next quote.
fn text<'a>(json: &'a str, key: &str) -> &'a str {
    let mark = format!("\"{key}\":\"");
    let from = json
        .find(&mark)
        .unwrap_or_else(|| panic!("no {key} in {json}"))
        + mark.len();
    json[from..].split('"').next().unwrap()
}

fn hottest(folder: &Path, result: &str) -> f64 {
    let run = text(result, "run");
    let report = std::fs::read_to_string(folder.join(format!("{run}.report.json"))).unwrap();
    let JsonValue::Object(report) = parse_canonical_json(&report).unwrap() else {
        panic!("expected an engineering report for {run}");
    };
    let JsonValue::Array(rows) = &report["qois"] else {
        panic!("missing quantities for {run}");
    };
    for row in rows {
        if let JsonValue::Object(fields) = row
            && matches!(&fields["name"], JsonValue::String(name) if name == "temperature-max")
            && let JsonValue::Number(temperature) = fields["value"]
        {
            return temperature;
        }
    }
    panic!("no maximum temperature for {run}");
}

/// Compiles alloy 7 with this conductivity into `folder/materials` and returns
/// the compiler's answer.
fn alloy(folder: &Path, conductivity: &str) -> String {
    std::fs::create_dir_all(folder.join("materials")).unwrap();
    let properties = PROPERTIES.replace("\t167\t", &format!("\t{conductivity}\t"));
    source(&folder.join("sheet"), MANIFEST, &properties);
    let (code, out) = frankensim(
        folder,
        &["material", "compile", "sheet", "materials/acme.pack"],
    );
    assert_eq!(code, 0, "{out}");
    println!(
        "alloy 7 at {conductivity} W/m/K: card {}",
        text(&out, "card")
    );
    out
}

#[test]
fn the_documented_folder_compiles_and_shows_what_it_says() {
    let folder = scratch();
    source(&folder.join("sheet"), MANIFEST, PROPERTIES);
    let (code, preview) = frankensim(&folder, &["material", "check", "sheet"]);
    assert_eq!(code, 0, "{preview}");
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
    // The output is a bare file name in the current folder.
    let (code, compiled) = frankensim(&folder, &["material", "compile", "sheet", "acme.fsmcdpk"]);
    assert_eq!(code, 0, "{compiled}");
    assert_eq!(
        text(&compiled, "state"),
        "acme-alloy-7/solid/as supplied rev 0"
    );
    assert_eq!(text(&compiled, "pack_hash"), text(&preview, "pack_hash"));
    let (code, checked) = frankensim(&folder, &["material", "check", "acme.fsmcdpk"]);
    assert_eq!(code, 0, "{checked}");
    for (key, value) in [
        ("card", text(&compiled, "card")),
        ("property", "thermal_conductivity"),
        ("value", "167"),
        ("uncertainty", "+-5 no confidence level given"),
        ("conditions", "T 230 to 400"),
    ] {
        assert_eq!(text(&checked, key), value, "{checked}");
    }
    assert!(text(&checked, "source").contains("ACME alloy 7, revision C"));
    // A second compile does not replace the card.
    let (code, again) = frankensim(&folder, &["material", "compile", "sheet", "acme.fsmcdpk"]);
    assert_eq!((code == 0, text(&again, "code")), (false, "output_exists"));
}

#[test]
fn a_mistake_names_its_file_line_and_remedy() {
    let folder = scratch();
    let second = "scalar\tk2\tsheet\tthermal_conductivity\t150\tW/m/K\tconstant\n\
                  uncertainty\tk2\tabsolute\t5\tW/m/K\tnot-given\t-\n\
                  validity\tk2\tT\t230\t400\tK\n";
    let no_source = MANIFEST.replace("citation\tSupplier sheet, ACME alloy 7, revision C\n", "");
    for (name, manifest, properties, place, remedy) in [
        (
            "unit",
            MANIFEST,
            PROPERTIES.replace("167\tW/m/K", "167\tW/m"),
            "unit/properties.tsv:3: ",
            "give the value in the unit named here",
        ),
        (
            "nosource",
            no_source.as_str(),
            PROPERTIES.to_owned(),
            "nosource/manifest.tsv:6: ",
            "insert the citation row",
        ),
        (
            "twice",
            MANIFEST,
            format!("{PROPERTIES}{second}"),
            "twice/properties.tsv:6: ",
            "keep one",
        ),
    ] {
        source(&folder.join(name), manifest, &properties);
        let card = format!("{name}.fsmcdpk");
        let (code, out) = frankensim(&folder, &["material", "compile", name, &card]);
        assert_ne!(code, 0, "{out}");
        assert!(text(&out, "message").starts_with(place), "{out}");
        assert!(text(&out, "fix").contains(remedy), "{out}");
        assert!(!folder.join(card).exists());
        println!("{name}: {} -> {}", text(&out, "message"), text(&out, "fix"));
    }
}

#[test]
fn measured_solder_hold_resolves_the_rate_and_geometry() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = scratch();
    for (id, rate, stress) in [
        ("solder-sn63pb37-shear-creep-mei1996", 1e-5, 5.39e6),
        ("solder-sac305-shear-creep-hsu2013", 5.5e-8, 0.977e6),
        ("solder-sac305-tensile-creep-hsu2013", 8.54e-8, 0.669e6),
    ] {
        let folder = root.join("data/matdb/seed-v1").join(id);
        let pack = format!("{id}.fsmatpk");
        let (code, card) = frankensim(
            &dir,
            &["material", "compile", folder.to_str().unwrap(), &pack],
        );
        assert_eq!(code, 0, "{card}");
        let file = root.join(format!("examples/material-discovery/{id}.json"));
        let hold = |file: &Path, area: &str| {
            frankensim(
                &dir,
                &[
                    "material",
                    "creep",
                    file.to_str().unwrap(),
                    &pack,
                    "0.2mm",
                    area,
                    "100s",
                ],
            )
        };
        let (code, out) = hold(&file, "1mm^2");
        assert_eq!(code, 0, "{out}");
        assert_eq!(text(&out, "pack_hash"), text(&card, "pack_hash"));
        let JsonValue::Object(report) = parse_canonical_json(&out).unwrap() else {
            panic!()
        };
        let slip = rate * 100. * 0.0002;
        for (name, expected) in [
            ("displacement_m", slip),
            ("dissipation_j", stress * 1e-6 * slip),
        ] {
            let JsonValue::Number(value) = report[name] else {
                panic!()
            };
            assert!((value - expected).abs() < expected * 1e-12, "{out}");
        }
        assert_eq!(hold(&file, "1mm").0, 4);
        assert_eq!(hold(&file, "0mm^2").0, 4);
        let wrong = dir.join(format!("{id}-wrong.json"));
        let source = std::fs::read_to_string(&file).unwrap();
        std::fs::write(&wrong, source.replace("MPa", "Pa")).unwrap();
        assert_eq!(hold(&wrong, "1mm^2").0, 4);
    }
}

#[test]
#[cfg(feature = "material-optics")]
fn optical_observer_uses_one_supported_state_and_preserves_wavelength_order() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = scratch();
    for (metal, green) in [("gold", 0.76112090), ("silver", 0.98688595)] {
        let id = format!("{metal}-template-stripped-mcpeak-2015");
        let folder = root.join("data/matdb/seed-v1").join(&id);
        let pack = format!("{metal}.fsmatpk");
        let (code, card) = frankensim(
            &dir,
            &["material", "compile", folder.to_str().unwrap(), &pack],
        );
        assert_eq!(code, 0, "{card}");
        let file = root.join(format!("examples/material-discovery/{id}.json"));
        let observe = |q: &Path| {
            frankensim(
                &dir,
                &["material", "reflectance", q.to_str().unwrap(), &pack],
            )
        };
        let (code, out) = observe(&file);
        assert_eq!(code, 0, "{out}");
        assert_eq!(text(&out, "pack_hash"), text(&card, "pack_hash"));
        let JsonValue::Object(report) = parse_canonical_json(&out).unwrap() else {
            panic!()
        };
        let JsonValue::Array(rows) = &report["samples"] else {
            panic!()
        };
        assert_eq!(rows.len(), 9);
        for (i, row) in rows.iter().enumerate() {
            let JsonValue::Object(row) = row else {
                panic!()
            };
            assert_eq!(
                row["wavelength_nm"],
                JsonValue::Number(380. + 50. * i as f64)
            );
            let JsonValue::Array(values) = &row["reflectance"] else {
                panic!()
            };
            assert_eq!(values.len(), 9);
            assert_eq!(values[8], JsonValue::Number(1.));
            if i == 3 {
                let JsonValue::Number(normal) = values[0] else {
                    panic!()
                };
                assert!((normal - green).abs() < 1e-8);
            }
        }
        let stale = dir.join(format!("{metal}-aged.json"));
        let q = std::fs::read_to_string(file).unwrap().replace(
            r#""source-fresh-surface", "value": "1""#,
            r#""source-fresh-surface", "value": "0""#,
        );
        std::fs::write(&stale, q).unwrap();
        let (code, out) = observe(&stale);
        assert_eq!(code, 4, "{out}");
        assert!(out.contains("cli-material-reflectance") && !out.contains("\"samples\""));
    }
}

#[test]
fn ordered_interface_source_replays_both_surfaces_and_contact_conditions() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = scratch();
    for finish in ["dry", "gl5-oil"] {
        let id = format!("kowalski-2025-engjl250-gbz12-bronze-{finish}-interface");
        let folder = root.join("data/matdb/seed-v1").join(&id);
        let file = root.join(format!("examples/material-discovery/{id}.json"));
        let json = std::fs::read_to_string(&file).unwrap();
        let JsonValue::Object(request) = parse_canonical_json(&json).unwrap() else {
            panic!("expected discovery request");
        };
        let pack = format!("{finish}.fsmcdpk");
        for words in [
            vec!["material", "compile", folder.to_str().unwrap(), &pack],
            vec!["material", "check", &pack],
        ] {
            let (code, out) = frankensim(&dir, &words);
            assert_eq!(code, 0, "{out}");
            let JsonValue::Object(report) = parse_canonical_json(&out).unwrap() else {
                panic!("expected interface report");
            };
            assert_eq!(report["interface_target"], request["target"]);
            assert!(out.contains(r#""name":"normal_force","kind":"legacy""#));
            assert!(out.contains(r#""name":"test_duration","kind":"legacy""#));
            assert!(!text(&out, "medium").is_empty());
        }
        let (code, out) = frankensim(&dir, &["discover", file.to_str().unwrap(), &pack]);
        assert_eq!(code, 0, "{out}");
        assert!(out.contains(r#""kind":"interface","status":"complete""#));
    }
}

#[test]
fn tabulated_material_curve_keeps_paired_si_samples() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let subject = "../../data/matdb/seed-v1/nasa-tn-d-8184-m19-material-deck";
    let (code, out) = frankensim(dir, &["material", "check", subject]);
    assert_eq!(code, 0, "{out}");
    let JsonValue::Object(data) = parse_canonical_json(&out).unwrap() else {
        panic!("expected material JSON");
    };
    let JsonValue::Array(properties) = &data["properties"] else {
        panic!("expected material rows");
    };
    let mut curves = properties.iter().filter_map(|p| match p {
        JsonValue::Object(row) => row.get("curve"),
        _ => None,
    });
    let Some(JsonValue::Object(curve)) = curves.next() else {
        panic!("missing magnetization curve");
    };
    assert_eq!(properties.len(), 6);
    assert!(curves.next().is_none());
    assert!(out.contains(r#""name":"magnetic_field_strength","kind":"legacy""#));
    assert_eq!(
        curve["axis"],
        JsonValue::String("magnetic_field_strength".into())
    );
    assert_eq!(curve["axis_unit"], JsonValue::String("m^-1·A".into()));
    assert_eq!(
        curve["interpolation"],
        JsonValue::String("tabulated".into())
    );
    let JsonValue::Array(points) = &curve["points_si"] else {
        panic!("missing points");
    };
    assert_eq!(points.len(), 14);
    assert_eq!(
        points[9],
        parse_canonical_json("[826.771653543307,1.39500279000558]").unwrap()
    );
}

#[test]
fn sheet_cycle_compiled_by_cli_drives_magnetic_memory() {
    use fs_matdb::{NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy};
    use fs_material::field_storage::{
        MAGNETIC_PERMEABILITY_DIMS,
        hysteresis::{HysteresisBranch, ScalarHysteresis},
    };
    use fs_qty::{Dims, Frequency, MagneticFluxDensity, QuantitySpec};

    let dir = scratch();
    let input = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/matdb/seed-v1/steel-50pn470-kang-ahn-2026"
    );
    let (code, out) = frankensim(&dir, &["material", "compile", input, "sheet.fsmatpk"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains(r#""name":"frequency","unit":"s^-1","kind":"dimensional""#));
    assert!(out.contains(r#""lookup":{"kind":"dimensional","axes":["#));
    let request =
        include_str!("../../../examples/material-discovery/steel-50pn470-kang-ahn-2026.json");
    let replay = |name: &str, q: &str| {
        std::fs::write(dir.join(name), q).unwrap();
        frankensim(&dir, &["material", "cycle", name, "sheet.fsmatpk"])
    };
    let (code, report) = replay("cycle.json", request);
    assert_eq!(code, 0, "{report}");
    assert_eq!(text(&report, "pack_hash"), text(&out, "pack_hash"));
    let JsonValue::Object(result) = parse_canonical_json(&report).unwrap() else {
        panic!()
    };
    let JsonValue::Array(samples) = &result["samples"] else {
        panic!()
    };
    assert_eq!(samples.len(), 257);
    let number = |key: &str| match result[key] {
        JsonValue::Number(n) => n,
        _ => panic!("not a number: {key}"),
    };
    assert!((number("heat_j_m3") - number("work_j_m3")).abs() < 1e-9);
    assert!((number("fitted_w_m3") - 9895.4134).abs() < 0.001);
    assert_eq!(number("measured_w_m3"), 9925.6);
    assert!((number("rmse_t") - 0.01745437).abs() < 1e-7);
    for (file, changed) in [
        ("fast.json", request.replace("60Hz", "400Hz")),
        ("small.json", request.replace("0.6T", "0.3T")),
        (
            "axis.json",
            request.replace("source-direction-known", "source-other-axis"),
        ),
    ] {
        let (code, message) = replay(file, &changed);
        assert_ne!(code, 0);
        assert!(message.contains("cli-material-cycle") && !message.contains("\"samples\""));
    }
    let pack =
        NormalizedPack::from_bytes(&std::fs::read(dir.join("sheet.fsmatpk")).unwrap()).unwrap();
    let point = |setpoint, hz, fit| {
        let mut q = QueryPoint::new();
        for (name, dims, v) in [
            ("frequency", Frequency::DIMS, hz),
            ("flux-density-setpoint", MagneticFluxDensity::DIMS, setpoint),
            ("prior-plastic-strain", Dims::NONE, 0.0),
            ("source-50pn470", Dims::NONE, 1.0),
            ("source-sy8219-single-sheet", Dims::NONE, 1.0),
            ("source-norm-cycle", Dims::NONE, 1.0),
            ("source-direction-known", Dims::NONE, 0.0),
            ("source-coating-and-anneal-known", Dims::NONE, 0.0),
            ("source-measured-gauge-known", Dims::NONE, 0.0),
            ("source-temperature-known", Dims::NONE, 0.0),
            ("source-sample-zero", Dims::NONE, 1.0),
        ] {
            q = q
                .with_quantity(name, QuantitySpec::dimensional(dims), v)
                .unwrap();
        }
        if fit {
            q = q
                .with_quantity(
                    "source-three-branch-fit",
                    QuantitySpec::dimensional(Dims::NONE),
                    1.0,
                )
                .unwrap();
        }
        q
    };
    let read = |name: &str, dims, q: &QueryPoint| {
        pack.claims()
            .query_typed(
                &PropertyKey::new(name, dims),
                q,
                SelectionPolicy::SingleClaimOnly,
            )
            .map(|v| v.evidence.value.value)
    };
    let fit = point(0.6, 60.0, true);
    let mu = |name: &str| read(name, MAGNETIC_PERMEABILITY_DIMS, &fit).unwrap();
    let h = |setpoint| {
        read(
            "cycle-field-maximum",
            Dims([-1, 0, 0, 0, 1, 0]),
            &point(setpoint, 60.0, false),
        )
        .unwrap()
    };
    let limit = h(0.6);
    let branches = ["quarter", "half", "three-quarter"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            let slope = mu(&format!("fitted-{name}-field-susceptibility"));
            let c = (i + 1) as f64 * limit / 4.0;
            HysteresisBranch {
                susceptibility_h_m: slope,
                pinning_field_a_m: c,
                saturation_polarization_t: slope * (limit - c),
            }
        })
        .collect();
    let law = ScalarHysteresis::new(mu("fitted-background-permeability"), limit, branches).unwrap();
    assert!(
        law.candidate_field(&law.initial_state(), limit + 1.0)
            .is_err()
    );
    for other in [point(0.6, 400.0, true), point(0.3, 60.0, true)] {
        assert!(
            read(
                "fitted-background-permeability",
                MAGNETIC_PERMEABILITY_DIMS,
                &other
            )
            .is_err()
        );
    }
    // Fit to B samples only. The 300 mT excitation is an out-of-fit
    // diagnostic of non-transfer, never a second supported calibration.
    for setpoint in [0.6, 0.3] {
        let peak = h(setpoint);
        let top = law.candidate_field(&law.initial_state(), peak).unwrap();
        let down = law.candidate_field(&top.state, -peak).unwrap();
        let up = law.candidate_field(&down.state, peak).unwrap();
        let heat = down.irreversible_heat_j_m3 + up.irreversible_heat_j_m3;
        assert!((heat - down.magnetic_work_j_m3 - up.magnetic_work_j_m3).abs() < 1e-9);
        let measured = read(
            "volumetric-core-loss",
            Dims([-1, 1, -3, 0, 0, 0]),
            &point(setpoint, 60.0, false),
        )
        .unwrap();
        let ratio = 60.0 * heat / measured;
        if setpoint == 0.6 {
            assert!((ratio - 1.0).abs() < 0.005, "{ratio}");
        } else {
            assert!((0.65..0.70).contains(&ratio), "{ratio}");
        }
    }
}

/// At 300 K a single conductivity would give 133200 W and a single
/// specific heat would take the block to 907 K. Integrate the tabulated
/// segments between the actual temperatures instead.
#[test]
fn silicon_conducts_and_stores_heat_only_inside_the_card() {
    let sheet = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/matdb/seed-v1/silicon-high-purity-thermal-reference");
    let fs_matdb::compiler::CompiledPack::Material(properties) =
        fs_matdb::compiler::own::compile_folder(&sheet, None).unwrap()
    else {
        panic!("expected the silicon property sheet")
    };
    let state = fs_matdb::MaterialStateId {
        chemistry: "High-purity silicon".into(),
        phase: "solid".into(),
        process: "crystalline".into(),
        revision: 0,
    };
    let pack = fs_matdb::NormalizedMaterialCardPack::new(state, properties).unwrap();
    let folder = scratch();
    std::fs::write(folder.join("silicon.fsmcdpk"), pack.to_bytes()).unwrap();
    for (kind, load, expected) in [
        ("stationary", 1200, Some(50_751.18)),
        ("stationary", 2500, None),
        ("transient", 100, Some(808.173_526_463_544_2)),
        ("transient", 400, None),
    ] {
        let (shape, model) = if kind == "stationary" {
            // Area / thickness = 1 m. Integrating k from 300 to 1200 K gives 50751.18 W/m.
            (
                "0.1m 0.1m",
                r#"(one-d-field 1))
  (source "a" :part "sample" :port "a" :history (constant LOADK))
  (source "b" :part "sample" :port "b" :history (constant 300K))
  (probe "reading" :kind field-quantity :target "sample"
    :quantity "heat_rate" :dims (2 1 -3 0 0 0) :sample-rate 1Hz)"#,
            )
        } else {
            // The heat-capacity integral from 300 to 808.173526 K is 1000 J / 0.002329 kg.
            (
                "0.01m 0.01m",
                r#"lumped)
  (source "heat" :part "sample" :port "thermal" :history (constant LOADW))
  (probe "reading" :kind thermocouple :target "sample" :sample-rate 10Hz)"#,
            )
        };
        let input = format!(
            r#"(assembly "silicon"
  (version 1) (units "SI") (seed 0x37)
  (versions (constellation "2026-07") (workspace "card-comparison"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 300K :ambient-pressure 101325Pa)
  (time-plan :horizon 10s :dt 0.1s :sample-rate 10Hz)
  (part "sample" :kind solid :geometry (box 0.01m {shape})
    :material "High-purity silicon" :query-at (temperature 300K source-high-purity 1)
    :physics (thermal) :fidelity {model})"#
        );
        let file = format!("{kind}-{load}.fsim");
        let ledger = format!("{kind}-{load}.db");
        std::fs::write(folder.join(&file), input.replace("LOAD", &load.to_string())).unwrap();
        let (code, result) = frankensim(
            &folder,
            &[
                "run",
                &file,
                &ledger,
                "--analysis",
                kind,
                "--materials",
                "silicon.fsmcdpk",
            ],
        );
        let Some(expected) = expected else {
            assert_ne!(code, 0, "{result}");
            assert!(result.contains("1685 K"), "{result}");
            continue;
        };
        assert_eq!(code, 0, "{result}");
        let (code, json) = frankensim(&folder, &["explain", text(&result, "run"), &ledger]);
        assert_eq!(code, 0, "{json}");
        let JsonValue::Object(explained) = parse_canonical_json(&json).unwrap() else {
            panic!("missing explanation");
        };
        let JsonValue::Object(series) = &explained["probe_series"] else {
            panic!("missing series");
        };
        let JsonValue::Array(probes) = &series["probes"] else {
            panic!("missing probes");
        };
        let value = probes.iter().find_map(|row| match row {
            JsonValue::Object(probe) if probe["name"] == JsonValue::String("reading".into()) => {
                Some(&probe["final"])
            }
            _ => None,
        });
        let Some(JsonValue::Number(value)) = value else {
            panic!("no final reading");
        };
        assert!(
            (value - expected).abs() < 1.0e-7,
            "{kind} {value} vs {expected}"
        );
    }
}

#[test]
fn product_variation_reaches_discovery_and_only_requested_budgets() {
    use fs_cli::{
        AssemblyAnalysisMode, AssemblyCancelPlan, CardPackKind, CardPackSet, RawCardPack,
        SolveRunId, explain_assembly_run, run_assembly,
    };
    use fs_ledger::Ledger;

    const SLAB: &str = r#"(assembly "plate"
      (version 1) (units "SI") (seed 0x13)
      (versions (constellation "2026-07") (workspace "supplier-test"))
      (budget (wall 60s) (mem 64MiB))
      (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
      (reference-state assembled)
      (environment :ambient-temp 300K :ambient-pressure 101325Pa)
      (time-plan :horizon 1s :dt 0.01s :sample-rate 100Hz)
      (part "plate" :kind solid :geometry (box 0.01m 0.05m 0.05m)
        :material "acme-alloy-7" :query-temp 300K
        :physics (thermal) :fidelity (one-d-field 1))
      (source "hot" :part "plate" :port "a" :history (constant 310K))
      (source "cold" :part "plate" :port "b" :history (constant 290K))
      (probe "flow" :kind field-quantity :target "plate"
        :quantity "heat_rate" :dims (2 1 -3 0 0 0) :sample-rate 1Hz)
      (requirement "limit" :probe "flow" :stat final :relation at-most :limit 880W)
    "#;
    let manifest = MANIFEST.replacen("manifest.v1", "manifest.v10", 1);
    let query = include_str!("../../../examples/material-discovery/supplier-alloy/at-300-k.json");
    for (has_tolerance, known_source) in [(true, true), (false, true), (true, false)] {
        let folder = scratch();
        let mut properties = PROPERTIES.to_owned();
        if !known_source {
            properties =
                properties.replace("absolute\t5\tW/m/K\tnot-given\t-", "unstated\t-\t-\t-\t-");
        }
        properties.push_str("variation\tk\tstandard-deviation\t3\tW/m/K\t20\tone-batch\n");
        if has_tolerance {
            properties.push_str("variation\tk\ttolerance\t7\tW/m/K\t-\t-\n");
        }
        source(&folder.join("sheet"), &manifest, &properties);
        std::fs::write(folder.join("query.json"), query).unwrap();
        let (code, card) = frankensim(&folder, &["material", "compile", "sheet", "plate.fsmcdpk"]);
        assert_eq!(code, 0, "{card}");
        let (code, answer) = frankensim(&folder, &["discover", "query.json", "plate.fsmcdpk"]);
        assert_eq!(code, 0, "{answer}");
        for data in [&card, &answer] {
            let expected = if has_tolerance { "7" } else { "null" };
            assert!(
                data.contains(&format!("\"tolerance_si\":{expected}")),
                "{data}"
            );
            assert!(data.contains("\"standard_deviation_si\":3"), "{data}");
            assert_eq!(text(data, "batch_scope"), "one-batch");
            assert_eq!(text(data, "uncertainty") == "not stated", !known_source);
        }
        let packs = CardPackSet::admit(vec![RawCardPack {
            kind: CardPackKind::Material,
            source: "plate".into(),
            bytes: std::fs::read(folder.join("plate.fsmcdpk")).unwrap(),
            expect: None,
        }])
        .unwrap();
        let budget = |extra: &str| {
            let ledger = Ledger::open(":memory:").unwrap();
            let (solved, _) = run_assembly(
                &ledger,
                format!("{SLAB}{extra})").as_bytes(),
                &packs,
                AssemblyAnalysisMode::Stationary,
                &mut || 0.0,
                AssemblyCancelPlan::default(),
            )
            .unwrap();
            let id = SolveRunId::parse_hex(&solved.run).unwrap();
            explain_assembly_run(&ledger, id)
                .unwrap()
                .qoi_budget_json
                .unwrap()
        };
        let measured = |json: &str, marker: &str| {
            let key = format!("{marker}\"state\":\"measured\",\"value\":");
            let tail = json
                .split_once(&key)
                .unwrap_or_else(|| panic!("{key} in {json}"))
                .1;
            tail.split(',').next().unwrap().parse::<f64>().unwrap()
        };
        // A ΔT / L = 5, hence ±5 and ±7 W/(m K) give ±25 and ±35 W.
        let parameters = "\"kind\":\"parameters\",";
        if known_source && has_tolerance {
            let base = budget("");
            assert!(!base.contains("product_tolerance") && !base.contains("product_corner"));
            assert!((measured(&base, parameters) - 25.0).abs() < 1e-10);
        }
        let q = budget("(envelope product-tolerance :property \"thermal-conductivity\")");
        if has_tolerance {
            assert!((measured(&q, "\"product_tolerance\":{") - 35.0).abs() < 1e-10);
        } else {
            assert!(q.contains("unstated product tolerance"), "{q}");
            assert!(!q.contains("product_corner"));
        }
        if known_source {
            assert!((measured(&q, "\"source_uncertainty\":{") - 25.0).abs() < 1e-10);
        }
        if known_source && has_tolerance {
            assert!((measured(&q, parameters) - 60.0).abs() < 1e-10);
        } else {
            assert!(
                q.contains("\"kind\":\"parameters\",\"state\":\"no-data\""),
                "{q}"
            );
        }
    }
}

#[test]
fn a_name_finds_one_card_or_lists_what_it_could_mean() {
    let folder = scratch();
    let compiled = alloy(&folder, "167");
    let hash = text(&compiled, "pack_hash");
    let query = include_str!("../../../examples/material-discovery/supplier-alloy/at-300-k.json");
    std::fs::write(folder.join("thermal.json"), query).unwrap();
    for operand in ["acme-alloy-7", hash, "materials", "materials/acme.pack"] {
        let (code, result) = frankensim(&folder, &["discover", "thermal.json", operand]);
        assert_eq!(code, 0, "{operand}: {result}");
        assert!(result.contains(&format!("\"hash\":\"{hash}\"")), "{result}");
        assert!(result.contains("\"lower_si\":167"), "{result}");
    }
    let annealed = MANIFEST.replace("as supplied", "annealed");
    source(&folder.join("annealed"), &annealed, PROPERTIES);
    let compile = [
        "material",
        "compile",
        "annealed",
        "materials/annealed.fsmcdpk",
    ];
    assert_eq!(frankensim(&folder, &compile).0, 0);

    let check = |name: &str| frankensim(&folder, &["material", "check", name]);
    let (code, one) = check("acme-alloy-7/solid/annealed rev 0");
    assert_eq!(code, 0, "{one}");
    assert!(text(&one, "file").ends_with("annealed.fsmcdpk"));
    assert_eq!(check("acme").0, 0, "the name of the file");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("missing.pack", folder.join("acme")).unwrap();
        let (code, broken) = check("acme");
        assert_ne!(code, 0, "broken link selected an installed card: {broken}");
        assert_eq!(text(&broken, "code"), "cli-material-read");
    }
    let (code, several) = check("acme-alloy-7");
    assert_eq!(
        (code == 0, text(&several, "code")),
        (false, "cli-card-name-ambiguous")
    );
    let (code, ambiguous) = frankensim(&folder, &["discover", "thermal.json", "acme-alloy-7"]);
    assert_ne!(code, 0);
    assert!(ambiguous.contains("cli-card-name-ambiguous"), "{ambiguous}");
    for state in [
        "acme-alloy-7/solid/as supplied rev 0",
        "acme-alloy-7/solid/annealed rev 0",
    ] {
        assert!(several.contains(state), "{several}");
        assert!(ambiguous.contains(state), "{ambiguous}");
    }
    let (code, none) = check("Alloy 7");
    assert_eq!(
        (code == 0, text(&none, "code")),
        (false, "cli-card-name-unknown")
    );

    // The catalog of a release: a card opens by its whole name, and a part of the name gets the names it fits.
    std::fs::create_dir(folder.join("catalog")).unwrap();
    for name in ["nickel-alloy-7-sheet", "nickel-alloy-9-sheet"] {
        let file = folder.join(format!("catalog/{name}.fsmcdpk"));
        std::fs::write(file, ALUMINUM).unwrap();
    }
    let (code, whole) = check("nickel-alloy-7-sheet");
    assert_eq!(code, 0, "{whole}");
    assert!(text(&whole, "file").ends_with("nickel-alloy-7-sheet.fsmcdpk"));
    let (code, part) = check("nickel alloy");
    assert_eq!(
        (code == 0, text(&part, "code")),
        (false, "cli-card-name-unknown")
    );
    for name in ["`nickel-alloy-7-sheet`", "`nickel-alloy-9-sheet`"] {
        assert!(part.contains(name), "{part}");
    }
}

#[test]
fn gas_names_give_the_source_molar_mass_with_both_packs_installed() {
    let folder = scratch();
    std::fs::create_dir(folder.join("materials")).unwrap();
    let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/matdb/seed-v1");
    let mut gases = Vec::new();
    for slug in [
        "argon",
        "carbon-dioxide",
        "helium",
        "neon",
        "nitrogen",
        "oxygen",
        "sulfur-hexafluoride",
        "water-vapor",
    ] {
        for source in [slug.to_owned(), format!("{slug}-nasa9-mcbride2002")] {
            let input = sources.join(&source);
            let output = format!("materials/{source}.pack");
            let (code, result) = frankensim(
                &folder,
                &["material", "compile", input.to_str().unwrap(), &output],
            );
            assert_eq!(code, 0, "{source}: {result}");
        }
        let source = std::fs::read_to_string(sources.join(slug).join("species.tsv")).unwrap();
        let row = source.lines().find(|s| s.starts_with("species\t")).unwrap();
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields[3], "g/mol");
        gases.push((fields[1].to_owned(), fields[2].parse::<f64>().unwrap()));
    }
    // Search the same mixed directory without giving any pack names.
    let supplier = alloy(&folder, "167");
    let query = include_str!("../../../examples/material-discovery/supplier-alloy/at-300-k.json");
    std::fs::write(folder.join("thermal.json"), query).unwrap();
    let (code, result) = frankensim(&folder, &["discover", "thermal.json"]);
    assert_eq!(code, 0, "{result}");
    assert!(result.contains(text(&supplier, "pack_hash")), "{result}");
    assert!(result.contains("\"lower_si\":167"), "{result}");

    for (name, grams_per_mole) in gases {
        let (code, species) = frankensim(&folder, &["material", "check", &name]);
        assert_eq!(code, 0, "{species}");
        assert_eq!(text(&species, "species"), name);
        let mass = text(&species, "molar_mass_kg_per_mol")
            .parse::<f64>()
            .unwrap();
        assert!((mass * 1_000.0 - grams_per_mole).abs() < 1e-12, "{species}");
        let (code, model) = frankensim(&folder, &["material", "check", &format!("nasa9:{name}")]);
        assert_eq!(code, 0, "{model}");
        assert_eq!(text(&model, "laws"), "nasa9-standard-state@1");
        assert_ne!(text(&model, "pack_hash"), text(&species, "pack_hash"));
    }
}

#[test]
fn run_accepts_a_named_pack_and_enforces_the_projects_binding() {
    let folder = scratch();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for file in ["slab.fsim", "slab.stl"] {
        std::fs::copy(
            root.join("tests/what_would_change").join(file),
            folder.join(file),
        )
        .unwrap();
    }
    alloy(&folder, "167");
    std::fs::copy(
        root.join("../../data/reference-project/aa6061.fsmcdpk"),
        folder.join("materials/plate.pack"),
    )
    .unwrap();
    let run = |name| frankensim(&folder, &["run", "slab.fsim", "--materials", name]);
    let (code, wrong) = run("acme-alloy-7");
    assert_ne!(
        code, 0,
        "equal conductivity is not the requested card: {wrong}"
    );
    let (code, solved) = run("AA6061");
    assert_eq!(code, 0, "{solved}");
    let expected = 293.15 + 80_000.0 * 0.0625 / 167.0;
    assert!((hottest(&folder, &solved) - expected).abs() < 1e-5);
    let (code, automatic) = frankensim(&folder, &["run", "slab.fsim"]);
    assert_eq!(code, 0, "{automatic}");
    assert!(automatic.contains("plate.pack"), "{automatic}");
}

#[test]
fn a_wrong_installed_pack_cannot_silently_select_the_builtin_food() {
    let folder = scratch();
    std::fs::create_dir(folder.join("materials")).unwrap();
    let name = "potato-fry-shoestring-frozen.fsmodpk";
    std::fs::write(folder.join("materials").join(name), ALUMINUM).unwrap();
    let request = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/kitchen_wasm_parity/commissary_fried_3200.request.json"
    );
    let (code, message) = frankensim(&folder, &["kitchen-run", request, "day"]);
    assert_ne!(code, 0, "{message}");
    assert!(message.contains(name), "{message}");
    assert!(
        message.contains("Expected model, found material-card"),
        "{message}"
    );
    assert!(!folder.join("day/kitchen_run.json").exists());
}

#[test]
fn kitchen_run_uses_a_named_food_pack_and_reports_its_hash() {
    let folder = scratch();
    std::fs::create_dir(folder.join("materials")).unwrap();
    // A material card can share the stem with a usable food model.
    std::fs::write(folder.join("materials/house-fries.fsmcdpk"), ALUMINUM).unwrap();
    let source = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/matdb/kitchen-v1/foods/potato-fry-shoestring-frozen"
    );
    let (code, compiled) = frankensim(
        &folder,
        &[
            "material",
            "compile",
            source,
            "materials/house-fries.fsmodpk",
        ],
    );
    assert_eq!(code, 0, "{compiled}");
    // One basket suffices. The embedded cards have no food called house-fries.
    let request = include_str!("kitchen_wasm_parity/commissary_fried_3200.request.json")
        .replace("potato-fry-shoestring-frozen", "house-fries");
    let mut request = parse_canonical_json(&request).unwrap();
    let mut at = &mut request;
    for key in [
        "operation",
        "schedule",
        "day_types",
        "production",
        "appliances",
        "fryer-twin-1",
        "loads",
    ] {
        let JsonValue::Object(map) = at else {
            panic!("missing {key}")
        };
        at = map.get_mut(key).unwrap();
    }
    let JsonValue::Array(loads) = at else {
        panic!("expected fryer loads")
    };
    loads.truncate(1);
    std::fs::write(
        folder.join("fryer.json"),
        write_canonical_json(&request).unwrap(),
    )
    .unwrap();
    let (code, result) = frankensim(&folder, &["kitchen-run", "fryer.json", "day"]);
    assert_eq!(code, 0, "{result}");
    let report = std::fs::read_to_string(folder.join("day/kitchen_run.json")).unwrap();
    assert_eq!(text(&report, "house-fries"), text(&compiled, "pack_hash"));

    let changes = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/kitchen_wasm_parity/commissary_fried_3200.changes.json"
    );
    let (code, result) = frankensim(
        &folder,
        &["kitchen-whatif", "fryer.json", changes, "compare"],
    );
    assert_eq!(code, 0, "{result}");
    let comparison = folder.join("compare");
    let base = std::fs::read_to_string(comparison.join("base.kitchen_run.json")).unwrap();
    assert_eq!(base, report);
    for option in ["option-01.kitchen_run.json", "option-02.kitchen_run.json"] {
        let day = std::fs::read_to_string(comparison.join(option)).unwrap();
        assert_eq!(text(&day, "house-fries"), text(&compiled, "pack_hash"));
    }
}

#[test]
fn series_trace_and_through_board_match_resistance_balance() {
    let work = scratch();
    let packs = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs")
        .canonicalize()
        .unwrap();
    let scene = include_str!("../../../examples/electrothermal/circuit_board.json").replace(
        "../assemblies/packs",
        &packs.to_string_lossy().replace('\\', "/"),
    );
    let run = |name: &str, input: &str| {
        std::fs::write(work.join(name), input).unwrap();
        frankensim(&work, &["electrothermal", name, "--layers"])
    };
    let pc2 = scene
        .replace("1.66mm", "1.68mm")
        .replace("0.00166", "0.00168")
        .replace("132um", "264um")
        .replace(r#""value": "2""#, r#""value": "4""#);
    for (board, source, depth, k) in [("pc1", &scene, 0.00166, 0.64), ("pc2", &pc2, 0.00168, 0.71)]
    {
        for amps in [0.0, 1.75, 3.5, 4.5] {
            let filename = format!("{board}-{amps}.json");
            let input = source.replace("3.5,", &format!("{amps},"));
            let (code, report) = run(&filename, &input);
            assert_eq!(code, 0, "{report}");
            let JsonValue::Object(row) = parse_canonical_json(&report).unwrap() else {
                panic!("{report}")
            };
            let value = |key: &str| match row[key] {
                JsonValue::Number(v) => v,
                _ => panic!("missing {key} in {report}"),
            };
            // The copper law is affine between 293.15 and 303.15 K. Eliminate
            // the trace temperature from R(T) and the whole series heat path.
            let geometry = 0.120 / 3.5e-8;
            let ohms = 1.7241e-8 * geometry + 1.32e-7 * 0.003 / 1e-6;
            let slope = (1.7922e-8 - 1.7241e-8) * geometry / 10.0;
            let r_th = (0.00015 / 61.0 + 0.00025 / 1.0 + depth / k) / 0.0004;
            let watts = amps * amps * ohms / (1.0 - amps * amps * slope * r_th);
            assert!((value("trace_temperature_k") - 293.15 - watts * r_th).abs() < 1e-8);
            assert!((value("joule_power_w") - watts).abs() < 1e-10);
            assert!((value("sink_heat_w") - watts).abs() < 1e-10);
            assert!((value("voltage_v") * amps - watts).abs() < 1e-10);
            let JsonValue::Array(segments) = &row["segments"] else {
                panic!("{report}")
            };
            let [JsonValue::Object(trace), JsonValue::Object(joint)] = segments.as_slice() else {
                panic!("{report}")
            };
            assert_eq!(trace["temperature"], JsonValue::String("local".into()));
            assert_eq!(trace["solidus_margin_k"], JsonValue::Null);
            assert_eq!(
                joint["temperature"],
                JsonValue::String("fixed-state".into())
            );
            let JsonValue::Number(margin) = joint["solidus_margin_k"] else {
                panic!("{report}")
            };
            assert!((490.15 - margin - value("trace_temperature_k")).abs() < 1e-10);
            assert_eq!(report.matches(r#""receipt":"#).count(), 5);
            assert_eq!(
                report,
                frankensim(&work, &["electrothermal", &filename, "--layers"]).1
            );
        }
    }
    for (index, invalid) in [
        scene.replace("0.00166", "0.00168"),
        scene.replace("132um", "264um"),
        scene.replace("86400s", "86399s"),
        scene.replace("source-alloy-sac305", "source-alloy-sn63pb37"),
        scene.replace(
            r#""length_m": 0.003"#,
            r#""length_m": 0.003, "solidus_property": "liquidus-temperature""#,
        ),
        scene.replace(
            r#""temperature": "fixed-state""#,
            r#""temperature": "local""#,
        ),
        scene.replace(r#""name": "copper_trace""#, r#""name": "sac305""#),
        // At 5.5 A one cell's centre is still inside the source support.
        // Its hot face exceeds 303.15 K.
        scene
            .replace("3.5,", "5.5,")
            .replace(r#""cells": 8"#, r#""cells": 1"#),
    ]
    .iter()
    .enumerate()
    {
        let (code, diagnostic) = run(&format!("bad-{index}.json"), invalid);
        assert_eq!(code, 4, "{diagnostic}");
        assert!(diagnostic.contains("electrothermal-layers"));
    }
}

#[test]
fn electrothermal_finds_the_installed_nickel_and_records_the_same_card_as_a_path() {
    let folder = scratch();
    std::fs::create_dir(folder.join("materials")).unwrap();
    std::fs::write(
        folder.join("materials/metal.fsmcdpk"),
        include_bytes!("../../../examples/system/nickel200/nickel-200-annealed.fsmcdpk"),
    )
    .unwrap();
    let scene = r#"{
        "schema":"frankensim.electrothermal.v1","cells":[3,1,1],"cell_size_m":0.01,
        "materials":[{"pack":"Nickel 200, UNS N02200","conducting":true,
          "temperature_axis":"temperature","temperature_kind":"absolute-temperature",
          "state":[{"name":"engineering-reference-model","value":"1","kind":"dimensional"},
            {"name":"source-specimens-matched","value":"0","kind":"dimensional"},
            {"name":"annealed-material","value":"1","kind":"dimensional"}]}],
        "material_indices":[0,0,0],"initial_temperature_k":300.0,
        "thermal_faces":[{"temperature_k":300.0},{"temperature_k":300.0},
          "adiabatic","adiabatic","adiabatic","adiabatic"],
        "electrodes":[{"lo":[0,0,0],"hi":[1,1,1],"voltage_v":0.0},
          {"lo":[2,0,0],"hi":[3,1,1],"current_a":100.0}],
        "numerics":{"max_passes":100,"max_thermal_passes":100,
          "temperature_tolerance_k":1e-9,"power_tolerance_w":1e-9,"relative_tolerance":1e-10,
          "conductivity_relative_tolerance":1e-10,"energy_tolerance":1e-12,"energy_max_iterations":2000}
    }"#;
    let name = "Nickel 200, UNS N02200";
    std::fs::write(folder.join("named.json"), scene).unwrap();
    std::fs::write(
        folder.join("path.json"),
        scene.replace(name, "materials/metal.fsmcdpk"),
    )
    .unwrap();
    let (code, named) = frankensim(&folder, &["electrothermal", "named.json"]);
    assert_eq!(code, 0, "{named}");
    let (code, explicit) = frankensim(&folder, &["electrothermal", "path.json"]);
    assert_eq!(code, 0, "{explicit}");
    assert_eq!(named, explicit);
    let (code, checked) = frankensim(&folder, &["material", "check", name]);
    assert_eq!(code, 0, "{checked}");
    assert_eq!(text(&named, "card_identity"), text(&checked, "card"));
    assert_eq!(text(&named, "pack_identity"), text(&checked, "pack_hash"));
    // A damaged scene-local file takes precedence over an installed namesake.
    std::fs::write(folder.join(name), b"invalid").unwrap();
    assert_ne!(frankensim(&folder, &["electrothermal", "named.json"]).0, 0);
}

#[test]
fn changing_the_supplier_conductivity_changes_the_heatsink_temperature() {
    let solve = |conductivity: &str| {
        let folder = scratch();
        let compiled = alloy(&folder, conductivity);
        let (code, out) = frankensim(&folder, &["new", "heatsink", "mine.txt"]);
        assert_eq!(code, 0, "{out}");
        let template = std::fs::read_to_string(folder.join("mine.txt")).unwrap();
        // Hold all cooling inputs fixed. Otherwise the short form repeats the
        // solve for each unstated pressure, leak and set of exposed faces.
        let mut input = template
            .replace("aluminum 6061-T6", "acme-alloy-7")
            .replace("fan 2 L/s", "fan 2 L/s, 42.3 Pa, leak 1.6 cm2");
        input.push_str("\ninsulated bottom, sides, ends\n");
        std::fs::write(folder.join("alloy.txt"), input).unwrap();
        let (code, out) = frankensim(&folder, &["run", "alloy.txt"]);
        assert_eq!(code, 0, "{out}");
        let full = std::fs::read_to_string(folder.join("alloy-full/alloy.fsim")).unwrap();
        assert!(full.contains(text(&compiled, "card")), "{full}");
        hottest(&folder, &out)
    };
    let better = solve("167");
    let poorer = solve("40");
    assert!(
        poorer > better,
        "40 W/m/K gave {poorer} K, 167 W/m/K gave {better} K"
    );
}
