//! G0/G3 CLI discovery checks with real canonical packs and FrankenSQLite.
//! Authored density and model values below are synthetic software fixtures.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, ConstitutiveModelCard, InitialStatePolicy, InterpolationPolicy, LawId, LawParameter,
    MODEL_PACK_TARGET_BASIS, MaterialStateId, ModelNormalizationReceipt, ModelNormalizationTarget,
    NormalizedMaterialCardPack, NormalizedModelPack, NormalizedPack, ObservationDataset,
    PropertyClaim, PropertyKey, PropertyValue, Provenance, UncertaintyModel, ValidityBoundSide,
};
use fs_qty::Dims;
use fs_qty::semantic::{QuantityKind, QuantitySpec, SemanticType, ValueForm};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn scratch() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "fs-cli-discovery-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn pack(id: &str, typed: bool) -> NormalizedMaterialCardPack {
    property_pack(id, typed, "density", 1000.0)
}

/// A one-claim card pack: `property` (kg/m3) holds `value` from 200 to 400 K,
/// backed by one authored observation.
fn property_pack(id: &str, typed: bool, property: &str, value: f64) -> NormalizedMaterialCardPack {
    let provenance = Provenance {
        source: "synthetic CLI density".into(),
        license: "CC0-1.0".into(),
        artifact: None,
    };
    let mut claims = ClaimSet::new();
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: "authored coupon".into(),
            method: "software test".into(),
            artifact: hash_bytes(id.as_bytes()),
            caveats: "not a measured material".into(),
            provenance: provenance.clone(),
        })
        .unwrap();
    let validity = if typed {
        ValidityDomain::unconstrained().with_quantity(
            "temperature",
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::AbsoluteTemperature,
                ValueForm::Static,
            )),
            200.0,
            400.0,
        )
    } else {
        ValidityDomain::unconstrained().with("temperature", 200.0, 400.0)
    };
    let dims = Dims([-3, 1, 0, 0, 0, 0]);
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(property, dims),
            value: PropertyValue::Scalar { value, dims },
            validity,
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![observation],
            provenance,
        })
        .unwrap();
    let claims = NormalizedPack::new(
        id,
        "synthetic-discovery-v1",
        hash_bytes(id.as_bytes()),
        "CC0-1.0",
        claims,
        vec![],
        vec![],
    )
    .unwrap();
    NormalizedMaterialCardPack::new(
        MaterialStateId {
            chemistry: id.into(),
            phase: "synthetic solid".into(),
            process: "authored".into(),
            revision: 0,
        },
        claims,
    )
    .unwrap()
}

fn request(domain: &str, properties: &str) -> String {
    format!(
        r#"{{"schema":"frankensim.discovery.v1","target":"materials","properties":{properties},"models":[],"domain":{domain},"selection":"single-claim-only"}}"#
    )
}

const DENSITY: &str = r#"[{"name":"density","unit":"kg/m3","kind":"dimensional"}]"#;
const LOCAL: &str =
    r#"{"mode":"local-state","axes":[{"name":"temperature","kind":"legacy","value":"300 K"}]}"#;

fn run(dir: &Path, source: &str, packs: &[PathBuf], json: bool) -> fs_cli::CommandOutput {
    let path = dir.join("request.json");
    std::fs::write(&path, source).unwrap();
    let mut args = vec!["discover".into(), path.to_str().unwrap().into()];
    args.extend(packs.iter().map(|p| p.to_str().unwrap().to_owned()));
    if json {
        args.push("--json".into());
    }
    fs_cli::run(args)
}

#[test]
fn g0_discover_binary_returns_complete_named_candidates_deterministically() {
    let dir = scratch();
    let first = pack("first", false);
    let second = pack("second", false);
    let paths = [dir.join("first.pack"), dir.join("second.pack")];
    std::fs::write(&paths[0], first.to_bytes()).unwrap();
    std::fs::write(&paths[1], second.to_bytes()).unwrap();
    let source = request(LOCAL, DENSITY);
    let output = run(&dir, &source, &paths, true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert_eq!(output.stdout.matches("\"status\":\"complete\"").count(), 2);
    assert!(output.stdout.contains("\"lower_si\":1000"));
    assert!(output.stdout.contains(&first.content_hash().to_hex()));
    assert!(
        output
            .stdout
            .contains("first/synthetic solid/authored rev 0")
    );
    assert!(output.stdout.contains("\"unknown_properties\":[]"));
    let reversed = run(
        &dir,
        &source,
        &[paths[1].clone(), paths[0].clone(), paths[0].clone()],
        true,
    );
    assert_eq!(
        output, reversed,
        "input order and exact duplicates cannot alter discovery"
    );
    let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("--json")
        .arg("discover")
        .arg(dir.join("request.json"))
        .args(&paths)
        .output()
        .unwrap();
    assert!(
        binary.status.success(),
        "{}",
        String::from_utf8_lossy(&binary.stderr)
    );
    assert_eq!(binary.stdout, output.stdout.as_bytes());
    assert!(binary.stderr.is_empty());
    let ratio = run(
        &dir,
        &request(
            LOCAL,
            r#"[{"name":"ratio","unit":"1","kind":"dimensional"}]"#,
        ),
        &paths,
        true,
    );
    assert_eq!(ratio.exit_code, fs_cli::exit::SUCCESS, "{}", ratio.stderr);
    assert!(ratio.stdout.contains("\"unknown_properties\":[\"ratio\"]"));
}

#[test]
fn discover_reads_the_installed_catalog_unless_paths_are_explicit() {
    let dir = scratch();
    std::fs::write(dir.join("request.json"), request(LOCAL, DENSITY)).unwrap();
    let search = |verb: &str, paths: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .current_dir(&dir)
            .env_remove("FRANKENSIM_LEDGER_DIR")
            .args(["--json", verb, "request.json"])
            .args(paths)
            .output()
            .unwrap()
    };
    let missing = search("discover", &[]);
    assert_eq!(missing.status.code(), Some(i32::from(fs_cli::exit::INPUT)));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("cli-discover-no-catalog"));

    let folder = dir.join("materials");
    std::fs::create_dir(&folder).unwrap();
    let first = pack("first", false);
    let last = pack("last", false);
    let bytes = first.to_bytes();
    // Discovery must reach past the explicit argument limit and collapse exact copies.
    for i in 0..32 {
        std::fs::write(folder.join(format!("first-{i}.fsmcdpk")), &bytes).unwrap();
    }
    std::fs::write(folder.join("last.pack"), last.to_bytes()).unwrap();
    let automatic = search("discover", &[]);
    assert!(automatic.status.success(), "{automatic:?}");
    let report = String::from_utf8(automatic.stdout).unwrap();
    assert_eq!(report.matches("\"status\":\"complete\"").count(), 2);
    assert!(report.contains(&first.content_hash().to_hex()));
    assert!(report.contains(&last.content_hash().to_hex()));
    let opened = search("run", &[]);
    assert!(opened.status.success(), "{opened:?}");
    let opened = String::from_utf8(opened.stdout).unwrap();
    assert!(opened.contains("\"solved_by\":\"discover\""));
    assert!(!opened.contains("default_ledger"));
    assert!(!dir.join("frankensim.db").exists());

    std::fs::write(folder.join("bad.pack"), b"broken").unwrap();
    let refused = search("discover", &[]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("bad.pack"));
    let explicit = search("discover", &["materials/last.pack"]);
    assert!(explicit.status.success(), "{explicit:?}");
    let report = String::from_utf8(explicit.stdout).unwrap();
    assert!(!report.contains(&first.content_hash().to_hex()));
    assert!(report.contains(&last.content_hash().to_hex()));
}

#[test]
fn g0_discover_reports_partial_local_support_and_full_envelope_gaps() {
    let dir = scratch();
    let path = dir.join("card.pack");
    std::fs::write(&path, pack("authored", false).to_bytes()).unwrap();
    let properties = r#"[{"name":"density","unit":"kg/m3","kind":"dimensional"},{"name":"specific-heat-capacity","unit":"J/kg/K","kind":"dimensional"}]"#;
    let output = run(&dir, &request(LOCAL, properties), &[path.clone()], true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert!(output.stdout.contains("\"status\":\"partial\""));
    assert!(
        output
            .stdout
            .contains("\"unknown_properties\":[\"specific-heat-capacity\"]")
    );
    let envelope = r#"{"mode":"envelope","axes":[{"name":"temperature","kind":"legacy","lower":"300 K","upper":"450 K"}]}"#;
    let output = run(&dir, &request(envelope, properties), &[path.clone()], true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS);
    assert!(output.stdout.contains("\"status\":\"unavailable\""));
    assert!(output.stdout.contains("450"));
    assert!(
        output
            .stdout
            .contains(r#"NoClaimInDomain { property: \"density\", considered: 1 }"#),
        "{}",
        output.stdout
    );
    assert!(
        output
            .stdout
            .contains(r#"point: QueryPoint { axes: {\"temperature\": 450.0}"#)
    );
    let text = run(&dir, &request(LOCAL, properties), &[path], false);
    assert!(text.stdout.contains("status=partial"));
    assert!(
        text.stdout
            .contains("property=density supported lower_si=1000")
    );
    assert!(
        text.stdout
            .contains("unknown_property=specific-heat-capacity")
    );
}

/// A name that is short for a published one is shown that name, and no value.
#[test]
fn g0_discover_offers_the_published_names_an_incomplete_name_could_mean() {
    let dir = scratch();
    let path = dir.join("bulk.pack");
    let bulk = property_pack("bulk", false, "bulk-density", 700.0);
    std::fs::write(&path, bulk.to_bytes()).unwrap();
    let source = request(LOCAL, DENSITY);
    let output = run(&dir, &source, &[path.clone()], true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert!(
        output.stdout.contains(
            "\"unknown_properties\":[\"density\"],\"possible_names\":[[\"bulk-density\"]]"
        ),
        "{}",
        output.stdout
    );
    assert!(!output.stdout.contains("\"lower_si\""));
    let text = run(&dir, &source, &[path], false);
    assert!(
        text.stdout
            .contains("unknown_property=density possible-names=bulk-density\n"),
        "{}",
        text.stdout
    );
}

/// A source that never says what grade it is keeps its value, but not the word
/// "complete", and the line that prints the value names what it left unsaid.
#[test]
fn g0_discover_names_the_conditions_a_source_never_states() {
    let dir = scratch();
    let path = dir.join("card.pack");
    std::fs::write(&path, pack("authored", false).to_bytes()).unwrap();
    let graded = r#"{"mode":"local-state","axes":[{"name":"grade-pvc","kind":"legacy","value":"1"},{"name":"temperature","kind":"legacy","value":"300 K"}]}"#;
    let source = request(graded, DENSITY);
    let output = run(&dir, &source, &[path.clone()], true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert!(output.stdout.contains("\"status\":\"unproven-conditions\""));
    assert!(!output.stdout.contains("\"status\":\"complete\""));
    assert!(output.stdout.contains("\"lower_si\":1000"));
    assert!(
        output
            .stdout
            .contains("\"undeclared_axes\":[\"grade-pvc\"]"),
        "{}",
        output.stdout
    );
    let text = run(&dir, &source, &[path], false);
    assert!(text.stdout.contains("status=unproven-conditions"));
    assert!(
        text.stdout
            .contains("property=density supported lower_si=1000 conditions-not-stated=grade-pvc"),
        "{}",
        text.stdout
    );
}

#[test]
fn g0_discover_typed_axes_preserve_conventions_and_convert_declared_units() {
    let dir = scratch();
    let path = dir.join("typed.pack");
    std::fs::write(&path, pack("typed", true).to_bytes()).unwrap();
    let typed = r#"{"mode":"local-state","axes":[{"name":"temperature","kind":"absolute-temperature","value":"26.85 degC"}]}"#;
    let output = run(&dir, &request(typed, DENSITY), &[path.clone()], true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert!(output.stdout.contains("\"status\":\"complete\""));
    let legacy = run(&dir, &request(LOCAL, DENSITY), &[path], true);
    assert_eq!(legacy.exit_code, fs_cli::exit::SUCCESS);
    assert!(legacy.stdout.contains("\"status\":\"unavailable\""));
    assert!(legacy.stdout.contains("Quantity"));
}

#[test]
fn g0_discover_request_refuses_unsupported_or_inconsistent_semantics() {
    let dir = scratch();
    let path = dir.join("unused.pack");
    // Request validation precedes file admission; the absent pack must not
    // obscure the exact malformed field in each case.
    for (source, expected) in [
        (
            request(
                LOCAL,
                r#"[{"name":"density","unit":"kg/m3","kind":"dimensional","tensor":{}}]"#,
            ),
            "tensor",
        ),
        (
            request(
                LOCAL,
                r#"[{"name":"density","unit":"kg/m3","kind":"pressure"}]"#,
            ),
            "disagrees",
        ),
        (
            request(
                r#"{"mode":"local-state","axes":[{"name":"T","kind":"legacy","value":"1 K","upper":"2 K"}]}"#,
                DENSITY,
            ),
            "upper",
        ),
        (
            request(
                r#"{"mode":"envelope","axes":[{"name":"T","kind":"legacy","lower":"400 K","upper":"300 K"}]}"#,
                DENSITY,
            ),
            "lower <= upper",
        ),
        (
            request(
                r#"{"mode":"local-state","axes":[{"name":"T","kind":"legacy","value":"1 K"},{"name":"T","kind":"legacy","value":"2 K"}]}"#,
                DENSITY,
            ),
            "duplicate domain axis",
        ),
        (
            request(
                r#"{"mode":"local-state","axes":[{"name":"T","kind":"absolute-temperature","value":"-1 K"}]}"#,
                DENSITY,
            ),
            "FiniteNonnegative",
        ),
    ] {
        let output = run(&dir, &source, &[path.clone()], true);
        assert_eq!(output.exit_code, fs_cli::exit::REFUSED, "{}", output.stderr);
        assert!(output.stderr.contains("cli-discover-request"));
        assert!(
            output.stderr.contains(expected),
            "expected {expected:?}: {}",
            output.stderr
        );
    }
}

#[test]
fn g0_discover_refuses_invalid_packs_and_does_not_infer_material_membership() {
    let dir = scratch();
    let path = dir.join("input.pack");
    let card = pack("unbound", false);
    std::fs::write(&path, card.claims_pack().to_bytes()).unwrap();
    let output = run(&dir, &request(LOCAL, DENSITY), &[path.clone()], true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS);
    assert!(output.stdout.contains("\"candidates\":[]"));
    assert!(output.stdout.contains("\"unknown_properties\":[]"));
    std::fs::write(&path, b"not a canonical pack").unwrap();
    let invalid = run(&dir, &request(LOCAL, DENSITY), &[path.clone()], true);
    assert_eq!(invalid.exit_code, fs_cli::exit::REFUSED);
    assert!(invalid.stderr.contains("cli-discover-pack"));
    let too_many = run(&dir, &request(LOCAL, DENSITY), &vec![path; 33], true);
    assert_eq!(too_many.exit_code, fs_cli::exit::INPUT);
    assert!(too_many.stderr.contains("cli-discover-pack-count"));
}

#[test]
fn g0_discover_preserves_model_requirements_and_refuses_malformed_pins() {
    let dir = scratch();
    let path = dir.join("card.pack");
    std::fs::write(&path, pack("no-associated-law", false).to_bytes()).unwrap();
    let source = request(LOCAL, DENSITY).replace(
        "\"models\":[]",
        r#""models":[{"law":"required-law","version":7}]"#,
    );
    let output = run(&dir, &source, &[path.clone()], true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert!(output.stdout.contains("\"status\":\"partial\""));
    assert!(
        output
            .stdout
            .contains("\"unknown_models\":[\"required-law@7\"]")
    );
    assert!(output.stdout.contains("Missing { available_versions: [] }"));
    assert!(output.stdout.contains("\"version\":7"));
    let malformed = source.replace("\"version\":7", "\"version\":7,\"pin\":\"not-a-hash\"");
    let output = run(&dir, &malformed, &[path], true);
    assert_eq!(output.exit_code, fs_cli::exit::REFUSED);
    assert!(
        output
            .stderr
            .contains("pin: expected a 64-digit content hash")
    );
}

/// A version-1 neo-Hookean parameter block under `law`, valid on 200-400 K,
/// as fs-couple's registered hyperelastic traction fixture authors it.
fn model(law: &str, mu_pa: f64) -> ConstitutiveModelCard {
    let source = hash_bytes(law.as_bytes());
    let pa = Dims([-1, 1, -2, 0, 0, 0]);
    let parameter = |value, dims| LawParameter { value, dims };
    ConstitutiveModelCard {
        law: LawId(law.into()),
        law_version: 1,
        parameters: [
            ("mu".into(), parameter(mu_pa, pa)),
            ("lambda".into(), parameter(0.0, pa)),
            ("stretch_limit".into(), parameter(5.0, Dims::NONE)),
        ]
        .into(),
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("temperature", 200.0, 400.0),
        sources: vec![source],
        provenance: Provenance {
            source: "synthetic CLI model".into(),
            license: "CC0-1.0".into(),
            artifact: Some(source),
        },
    }
}

/// The models with one SI normalization receipt per parameter and per
/// temperature bound, as fs-matdb-store's discovery battery records them.
fn model_pack(id: &str, models: Vec<ConstitutiveModelCard>) -> NormalizedModelPack {
    let source = hash_bytes(id.as_bytes());
    let receipt = |target, dims, basis: &str| {
        ModelNormalizationReceipt::new(
            target,
            source,
            dims,
            1.0,
            0.0,
            basis,
            MODEL_PACK_TARGET_BASIS,
            None,
            None,
        )
    };
    let mut receipts = Vec::new();
    for card in &models {
        let model = card.content_hash();
        for (parameter, value) in &card.parameters {
            let target = ModelNormalizationTarget::Parameter {
                model,
                parameter: parameter.clone(),
            };
            receipts.push(receipt(target, value.dims, "synthetic SI"));
        }
        for side in [ValidityBoundSide::Lower, ValidityBoundSide::Upper] {
            let target = ModelNormalizationTarget::ValidityBound {
                model,
                axis: "temperature".into(),
                side,
            };
            receipts.push(receipt(target, Dims([0, 0, 0, 1, 0, 0]), "K"));
        }
    }
    NormalizedModelPack::new(
        id,
        "synthetic-discovery-v1",
        source,
        "CC0-1.0",
        models,
        receipts,
    )
    .unwrap()
}

#[test]
fn g0_discover_binary_supports_registered_hyperelastic_laws_and_keeps_other_gaps() {
    let dir = scratch();
    let paths = [dir.join("models.pack")];
    let density = pack("elastomer", false);
    let neo_hookean = model("neo-hookean-log", 6e5);
    let models = model_pack(
        "elastomer-models",
        vec![neo_hookean.clone(), model("unregistered-law", 3e5)],
    );
    let card = NormalizedMaterialCardPack::new_with_models(
        density.card().id().clone(),
        density.claims_pack().clone(),
        models,
    )
    .unwrap();
    std::fs::write(&paths[0], card.to_bytes()).unwrap();
    let both = r#""models":[{"law":"neo-hookean-log","version":1},{"law":"unregistered-law","version":1}]"#;
    let source = request(LOCAL, DENSITY).replace("\"models\":[]", both);
    let output = run(&dir, &source, &paths, true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert!(output.stdout.contains("\"unknown_models\":[]"));
    assert!(output.stdout.contains("\"status\":\"partial\""));
    assert!(output.stdout.contains(&format!(
        r#"{{"law":"neo-hookean-log","version":1,"status":"supported","detail":"model={} initial_state=ZeroInternalState","undeclared_axes":[]}}"#,
        neo_hookean.content_hash()
    )));
    assert!(output.stdout.contains(
        r#"{"law":"unregistered-law","version":1,"status":"gap","detail":"Implementation {"#
    ));
    assert!(
        output
            .stdout
            .contains(r#"UnknownLaw { law: \"unregistered-law\", version: 1 }"#)
    );
    let only = source.replace(r#",{"law":"unregistered-law","version":1}"#, "");
    let output = run(&dir, &only, &paths, true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert!(output.stdout.contains("\"status\":\"complete\""));
    assert!(!output.stdout.contains("\"status\":\"gap\""));
}

fn vft_model_card(t_min: f64, t_max: f64) -> ConstitutiveModelCard {
    let source = hash_bytes(b"vft-viscosity-discover-fixture");
    let pa_s = Dims([-1, 1, -1, 0, 0, 0]);
    let kelvin = Dims([0, 0, 0, 1, 0, 0]);
    let p = |value, dims| LawParameter { value, dims };
    ConstitutiveModelCard {
        law: LawId("vft-viscosity".into()),
        law_version: 1,
        parameters: [
            ("mu_0".into(), p(1.0e-4, pa_s)),
            ("B".into(), p(800.0, kelvin)),
            ("T_0".into(), p(180.0, kelvin)),
            ("T_ref".into(), p(300.0, kelvin)),
        ]
        .into(),
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", t_min, t_max),
        sources: vec![source],
        provenance: Provenance {
            source: "synthetic CLI VFT model".into(),
            license: "CC0-1.0".into(),
            artifact: Some(source),
        },
    }
}

fn fourier_model_card(t_min: f64, t_max: f64) -> ConstitutiveModelCard {
    let source = hash_bytes(b"fourier-conduction-discover-fixture");
    let w_mk = Dims([1, 1, -3, -1, 0, 0]);
    let w_mk2 = Dims([1, 1, -3, -2, 0, 0]);
    let kelvin = Dims([0, 0, 0, 1, 0, 0]);
    let p = |value, dims| LawParameter { value, dims };
    ConstitutiveModelCard {
        law: LawId("fourier-thermal-conduction".into()),
        law_version: 1,
        parameters: [
            ("k_ref".into(), p(45.0, w_mk)),
            ("dk_dT".into(), p(-0.02, w_mk2)),
            ("T_ref".into(), p(300.0, kelvin)),
        ]
        .into(),
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", t_min, t_max),
        sources: vec![source],
        provenance: Provenance {
            source: "synthetic CLI Fourier model".into(),
            license: "CC0-1.0".into(),
            artifact: Some(source),
        },
    }
}

fn model_pack_on_axis(
    id: &str,
    axis: &str,
    axis_dims: Dims,
    axis_basis: &str,
    models: Vec<ConstitutiveModelCard>,
) -> NormalizedModelPack {
    let source = hash_bytes(id.as_bytes());
    let receipt = |target, dims, basis: &str| {
        ModelNormalizationReceipt::new(
            target,
            source,
            dims,
            1.0,
            0.0,
            basis,
            MODEL_PACK_TARGET_BASIS,
            None,
            None,
        )
    };
    let mut receipts = Vec::new();
    for card in &models {
        let model = card.content_hash();
        for (parameter, value) in &card.parameters {
            let target = ModelNormalizationTarget::Parameter {
                model,
                parameter: parameter.clone(),
            };
            receipts.push(receipt(target, value.dims, "synthetic SI"));
        }
        for side in [ValidityBoundSide::Lower, ValidityBoundSide::Upper] {
            let target = ModelNormalizationTarget::ValidityBound {
                model,
                axis: axis.into(),
                side,
            };
            receipts.push(receipt(target, axis_dims, axis_basis));
        }
    }
    NormalizedModelPack::new(
        id,
        "synthetic-discovery-v1",
        source,
        "CC0-1.0",
        models,
        receipts,
    )
    .unwrap()
}

#[test]
fn g0_discover_binary_supports_standard_non_hyperelastic_laws_and_refuses_unknown() {
    let dir = scratch();
    let paths = [dir.join("standard-models.pack")];
    let provenance = Provenance {
        source: "synthetic CLI oil density".into(),
        license: "CC0-1.0".into(),
        artifact: None,
    };
    let mut claims = ClaimSet::new();
    let obs = claims
        .register_observation(ObservationDataset {
            specimen: "authored oil coupon".into(),
            method: "software test".into(),
            artifact: hash_bytes(b"standard-oil"),
            caveats: "not a measured material".into(),
            provenance: provenance.clone(),
        })
        .unwrap();
    let dims = Dims([-3, 1, 0, 0, 0, 0]);
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("density", dims),
            value: PropertyValue::Scalar { value: 850.0, dims },
            validity: ValidityDomain::unconstrained().with("T", 250.0, 420.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![obs],
            provenance,
        })
        .unwrap();
    let claims_pack = NormalizedPack::new(
        "standard-oil",
        "synthetic-discovery-v1",
        hash_bytes(b"standard-oil"),
        "CC0-1.0",
        claims,
        vec![],
        vec![],
    )
    .unwrap();
    let vft = vft_model_card(250.0, 420.0);
    let fourier = fourier_model_card(250.0, 420.0);
    let models = model_pack_on_axis(
        "standard-oil-models",
        "T",
        Dims([0, 0, 0, 1, 0, 0]),
        "K",
        vec![vft.clone(), fourier.clone()],
    );
    let card = NormalizedMaterialCardPack::new_with_models(
        MaterialStateId {
            chemistry: "standard-oil".into(),
            phase: "liquid".into(),
            process: "authored".into(),
            revision: 0,
        },
        claims_pack,
        models,
    )
    .unwrap();
    std::fs::write(&paths[0], card.to_bytes()).unwrap();

    let local_t = r#"{"mode":"local-state","axes":[{"name":"T","kind":"legacy","value":"300 K"}]}"#;
    let source = request(local_t, DENSITY).replace(
        "\"models\":[]",
        r#""models":[{"law":"vft-viscosity","version":1},{"law":"fourier-thermal-conduction","version":1}]"#,
    );
    let output = run(&dir, &source, &paths, true);
    assert_eq!(output.exit_code, fs_cli::exit::SUCCESS, "{}", output.stderr);
    assert!(
        output.stdout.contains("\"status\":\"complete\""),
        "{}",
        output.stdout
    );
    assert!(output.stdout.contains(&format!(
        r#"{{"law":"vft-viscosity","version":1,"status":"supported","detail":"model={} initial_state=ZeroInternalState","undeclared_axes":[]}}"#,
        vft.content_hash()
    )));
    assert!(output.stdout.contains(&format!(
        r#"{{"law":"fourier-thermal-conduction","version":1,"status":"supported","detail":"model={} initial_state=ZeroInternalState","undeclared_axes":[]}}"#,
        fourier.content_hash()
    )));

    // Out-of-domain envelope refuses completeness for both standard laws.
    let ood = r#"{"mode":"envelope","axes":[{"name":"T","kind":"legacy","lower":"300 K","upper":"500 K"}]}"#;
    let ood_req = request(ood, DENSITY).replace(
        "\"models\":[]",
        r#""models":[{"law":"vft-viscosity","version":1}]"#,
    );
    let ood_out = run(&dir, &ood_req, &paths, true);
    assert_eq!(
        ood_out.exit_code,
        fs_cli::exit::SUCCESS,
        "{}",
        ood_out.stderr
    );
    assert!(
        ood_out.stdout.contains("\"status\":\"unavailable\""),
        "{}",
        ood_out.stdout
    );
}
