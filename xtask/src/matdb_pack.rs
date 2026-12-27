//! Command-line parsing, diagnostics and optional input export for the shared compiler.

use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use fs_blake3::ContentHash;
use fs_matdb::MaterialStateId;
use fs_matdb::compiler::{CompileError, cli_input_hash, compile_verified, source_inputs_json};

mod catalog;
pub(super) use catalog::cmd_matdb_catalog;
#[cfg(test)]
mod constitutive;

fn print_refusal_decisions(error: &CompileError, input_hash: Option<ContentHash>) {
    for row in error.decision_rows(input_hash) {
        println!("{row}");
    }
}

/// Compile a strict source manifest twice and publish one verified new artifact.
pub(super) fn cmd_matdb_pack(root: &Path, args: &[String]) -> Result<(), String> {
    let (manifest_path, output_path, material_state, source_inputs_path, models_path, species_path) =
        match parse_cli(root, args) {
            Ok(paths) => paths,
            Err(error) => {
                print_refusal_decisions(&error, Some(cli_input_hash(args)));
                return Err(error.to_string());
            }
        };
    let mut output = compile_verified(
        &manifest_path,
        material_state.as_ref(),
        models_path.as_deref(),
        species_path.as_deref(),
    )
    .map_err(|error| {
        print_refusal_decisions(&error, error.input_hash);
        error.to_string()
    })?;

    // Prepare the original inputs before publication so a changed source
    // cannot leave a new artifact behind.
    let source_inputs = source_inputs_path
        .as_ref()
        .map(|_| source_inputs_json(&manifest_path, output.pack.source_artifact()))
        .transpose()
        .map_err(|error| error.to_string())?;
    output.publish(&output_path).map_err(|error| {
        println!("{}", error.publication_row(&output.pack));
        error.to_string()
    })?;
    if let (Some(path), Some(inputs)) = (&source_inputs_path, &source_inputs) {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| format!("cannot create original source-input export: {error}"))?;
        file.write_all(inputs.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|error| format!("cannot write original source-input export: {error}"))?;
    }
    for row in output.decision_rows() {
        println!("{row}");
    }
    eprintln!(
        "matdb pack OK: {} bytes, hash {}, {} decisions",
        output.bytes.len(),
        output.pack.content_hash(),
        output.decision_rows().len()
    );
    Ok(())
}

/// Manifest, output, material state, source-input export, model and species manifests.
type CliPaths = (
    PathBuf,
    PathBuf,
    Option<MaterialStateId>,
    Option<PathBuf>,
    Option<PathBuf>,
    Option<PathBuf>,
);

fn parse_cli(root: &Path, args: &[String]) -> Result<CliPaths, CompileError> {
    let mut manifest = None;
    let mut output = None;
    let mut material_state = None;
    let mut source_inputs = None;
    let mut models = None;
    let mut species = None;
    let mut index = 0;
    while index < args.len() {
        let option = &args[index];
        if option == "--material-state" {
            if material_state.is_some() {
                return Err(CompileError::new(
                    "invalid_cli",
                    "arguments",
                    "--material-state was supplied more than once",
                ));
            }
            let fields = args.get(index + 1..index + 5).ok_or_else(|| {
                CompileError::new(
                    "invalid_cli",
                    "arguments",
                    "--material-state requires CHEMISTRY PHASE PROCESS REVISION",
                )
            })?;
            if fields[..3]
                .iter()
                .any(|field| field.trim().is_empty() || field.starts_with("--"))
            {
                return Err(CompileError::new(
                    "invalid_cli",
                    "arguments",
                    "--material-state requires three nonempty identity fields before REVISION",
                ));
            }
            let revision = fields[3].parse::<u32>().map_err(|_| {
                CompileError::new(
                    "invalid_cli",
                    "arguments",
                    "--material-state REVISION must be an unsigned integer",
                )
            })?;
            if revision != 0 {
                return Err(CompileError::new(
                    "invalid_material_state",
                    "material-state",
                    "named material-card packs require revision 0; later revisions need an explicit predecessor lineage",
                ));
            }
            material_state = Some(MaterialStateId {
                chemistry: fields[0].clone(),
                phase: fields[1].clone(),
                process: fields[2].clone(),
                revision,
            });
            index += 5;
            continue;
        }
        let value = args.get(index + 1).ok_or_else(|| {
            CompileError::new(
                "invalid_cli",
                "arguments",
                format!("option {option:?} requires one path"),
            )
        })?;
        let slot = match option.as_str() {
            "--manifest" => &mut manifest,
            "--out" => &mut output,
            "--source-inputs" => &mut source_inputs,
            "--models" => &mut models,
            "--species" => &mut species,
            _ => {
                return Err(CompileError::new(
                    "invalid_cli",
                    "arguments",
                    format!(
                        "unknown option {option:?}; expected --manifest, --out, --material-state, --source-inputs, --models, or --species"
                    ),
                ));
            }
        };
        if slot.replace(resolve_cli_path(root, value)).is_some() {
            return Err(CompileError::new(
                "invalid_cli",
                "arguments",
                format!("option {option:?} was supplied more than once"),
            ));
        }
        index += 2;
    }
    let manifest = manifest.ok_or_else(|| {
        CompileError::new(
            "invalid_cli",
            "arguments",
            "missing required --manifest path",
        )
    })?;
    let output = output.ok_or_else(|| {
        CompileError::new("invalid_cli", "arguments", "missing required --out path")
    })?;
    if manifest == output {
        return Err(CompileError::new(
            "invalid_cli",
            "arguments",
            "manifest and output paths must differ",
        ));
    }
    if source_inputs
        .as_ref()
        .is_some_and(|path| path == &manifest || path == &output)
    {
        return Err(CompileError::new(
            "invalid_cli",
            "arguments",
            "source-input export, manifest and pack output paths must differ",
        ));
    }
    if (models.is_some() || species.is_some()) && material_state.is_none() {
        return Err(CompileError::new(
            "invalid_cli",
            "arguments",
            "--models/--species bind to a named card and require --material-state",
        ));
    }
    if species.as_ref().is_some_and(|p| p == &output) {
        return Err(CompileError::new(
            "invalid_cli",
            "arguments",
            "species manifest and output paths must differ",
        ));
    }
    Ok((
        manifest,
        output,
        material_state,
        source_inputs,
        models,
        species,
    ))
}

fn resolve_cli_path(root: &Path, raw: &str) -> PathBuf {
    let path = PathBuf::from(raw);
    if path.is_absolute() {
        path
    } else {
        root.join(path)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use fs_matdb::compiler::compile_manifest;
    use fs_matdb::{
        ElasticTensorOrder, NormalizedInterfacePack, NormalizedMaterialCardPack, NormalizedPack,
        PropertyKey, UncertaintyModel,
    };
    use fs_qty::semantic::{FrequencyConvention, QuantityKind, SemanticType, ValueForm};
    use fs_qty::{Dims, QuantitySpec};
    use std::collections::BTreeSet;
    use std::fs;

    // Input and expected output versions are independent of the decoder.
    const MANIFEST_HEADER: &str = "frankensim.matdb-manifest.v1";
    const SAMPLE_MANIFEST_HEADER: &str = "frankensim.matdb-manifest.v5";
    const TENSOR_MANIFEST_HEADER: &str = "frankensim.matdb-manifest.v6";
    const STRAIN_MANIFEST_HEADER: &str = "frankensim.matdb-manifest.v7";
    const STRESS_MANIFEST_HEADER: &str = "frankensim.matdb-manifest.v8";
    const MATERIAL_PROFILE: &str = "material-tsv-v1";
    const INTERFACE_PROFILE: &str = "interface-tsv-v1";
    const SAMPLE_COMPILER_ID: &str = "frankensim-matdb-pack-compiler-v5";
    const SAMPLE_INTERFACE_COMPILER_ID: &str = "frankensim-matdb-interface-pack-compiler-v5";
    const TENSOR_COMPILER_ID: &str = "frankensim-matdb-pack-compiler-v6";
    const TENSOR_INTERFACE_COMPILER_ID: &str = "frankensim-matdb-interface-pack-compiler-v6";
    const STRAIN_COMPILER_ID: &str = "frankensim-matdb-pack-compiler-v7";
    const STRAIN_INTERFACE_COMPILER_ID: &str = "frankensim-matdb-interface-pack-compiler-v7";
    const STRESS_COMPILER_ID: &str = "frankensim-matdb-pack-compiler-v8";
    const STRESS_INTERFACE_COMPILER_ID: &str = "frankensim-matdb-interface-pack-compiler-v8";

    fn tensor_order(order: &str) -> ElasticTensorOrder {
        match order {
            "xx-yy-zz-xy-yz-zx" => ElasticTensorOrder::XxYyZzXyYzZx,
            "xx-yy-zz-yz-zx-xy" => ElasticTensorOrder::XxYyZzYzZxXy,
            _ => panic!("unknown fixture order {order}"),
        }
    }

    static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

    fn fixture_dir() -> PathBuf {
        loop {
            let sequence = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "frankensim-matdb-pack-test-{}-{sequence}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return path,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("unique fixture directory: {error}"),
            }
        }
    }

    pub(super) fn manifest(profile: &str, redistribution: bool) -> String {
        let redistribution = if redistribution {
            "redistribution\tpermitted\tCC-BY-4.0 redistribution with attribution\n"
        } else {
            ""
        };
        format!(
            "{MANIFEST_HEADER}\n\
             pack_id\tfixture-alloy-x\n\
             {redistribution}\
             citation\tfixture handbook table 7\n\
             license\tCC-BY-4.0\n\
             source\tprimary\tsource.tsv\t{profile}\n"
        )
    }

    pub(super) fn write_fixture(manifest_text: &str, source_text: &str) -> (PathBuf, PathBuf) {
        let directory = fixture_dir();
        let manifest_path = directory.join("manifest.tsv");
        let source_path = directory.join("source.tsv");
        fs::write(&manifest_path, manifest_text).expect("manifest fixture");
        fs::write(&source_path, source_text).expect("source fixture");
        (manifest_path, directory)
    }

    const SPARSE_SAMPLES: &str = concat!(
        "frankensim.matdb-source.v2\n",
        "observation\ttest\tsynthetic specimen\tsynthetic sparse sweep\tno empirical claim\n",
        "sample\tp1\ttest\tresponse\t10\t1\ttemperature\t300\tK\tfrequency\t2\tHz\n",
        "uncertainty\tp1\tunstated\t-\t-\t-\t-\n",
        "sample\tp2\ttest\tresponse\t20\t1\ttemperature\t400\tK\tfrequency\t4\tHz\n",
        "uncertainty\tp2\tunstated\t-\t-\t-\t-\n",
        "sample\tq1\ttest\tloss\t1\t1\ttemperature\t300\tK\tfrequency\t2\tHz\n",
        "uncertainty\tq1\tunstated\t-\t-\t-\t-\n",
    );

    fn sample_manifest(profile: &str) -> String {
        manifest(profile, true).replacen(MANIFEST_HEADER, SAMPLE_MANIFEST_HEADER, 1)
            + "axis\ttemperature\tT\tabsolute-temperature\naxis\tfrequency\tf\tcyclic-frequency\n"
    }

    fn stress_fixture(
        profile: &str,
        notation: &str,
        order: &str,
        unit: &str,
    ) -> (String, String, [PropertyKey; 6]) {
        let mut manifest =
            manifest(profile, true).replacen(MANIFEST_HEADER, STRESS_MANIFEST_HEADER, 1)
                + "axis\tT\tT\tabsolute-temperature\n";
        let mut source = concat!("frankensim.matdb-source.v1\n",
            "observation\ttest\tsynthetic specimen\tsynthetic clamped thermal stress\tno empirical validation claim\n").to_owned();
        // Independent closed-form stress: E=1200 Pa, nu=1/4,
        // elastic strain [-.01,-.02,-.03,-.004,.006,-.008], rotated
        // about z with cos=3/5, sin=4/5. Physical tensor shear here.
        let physical = [-40.8576, -45.5424, -57.6, 5.6832, -2.688, -9.216];
        let positions = if order == "xx-yy-zz-xy-yz-zx" {
            [0, 1, 2, 3, 4, 5]
        } else {
            [0, 1, 2, 4, 5, 3]
        };
        let unit_scale = if unit == "Pa" { 1.0 } else { 1000.0 };
        let keys = core::array::from_fn(|index| {
            let record = format!(
                "stress-component\ts{index}\t{notation}\t{order}\t{}\t{}\t{index}",
                ContentHash([1; 32]).to_hex(),
                ContentHash([2; 32]).to_hex()
            );
            use fs_matdb::{StressTensorBasis, StressTensorComponent, StressTensorNotation};
            let component = StressTensorComponent::new(
                StressTensorBasis {
                    notation: match notation {
                        "tensor" => StressTensorNotation::Tensor,
                        "engineering" => StressTensorNotation::Engineering,
                        "mandel" => StressTensorNotation::Mandel,
                        _ => panic!("unknown fixture notation {notation}"),
                    },
                    order: tensor_order(order),
                    frame: ContentHash([1; 32]),
                },
                ContentHash([2; 32]),
                u8::try_from(index).unwrap(),
            )
            .unwrap();
            manifest.push_str(&record);
            manifest.push('\n');
            let shear_scale = if notation == "mandel" && index >= 3 {
                core::f64::consts::SQRT_2
            } else {
                1.0
            };
            let value = physical[positions[index]] * shear_scale / unit_scale;
            let uncertainty = 0.5 / unit_scale;
            source.push_str(&format!(
                "scalar\ts{index}\ttest\tstress\t{value}\t{unit}\tconstant\n\
                 uncertainty\ts{index}\tabsolute\t{uncertainty}\t{unit}\t0.95\t1\n\
                 validity\ts{index}\tT\t300\t300\tK\n"
            ));
            PropertyKey::new("stress", fs_qty::Pressure::DIMS)
                .with_stress_component(component)
                .unwrap()
        });
        if profile == INTERFACE_PROFILE {
            source.push_str(concat!(
                "surface_a\tsynthetic-a\tsolid\tfixture\t0\tframe-a\n",
                "surface_b\tsynthetic-b\tsolid\tfixture\t0\tframe-b\n",
                "context\tdry\t-\tsynthetic environment\tsynthetic history\n"
            ));
        }
        (manifest, source, keys)
    }

    #[test]
    fn g1_g3_stress_source_units_contexts_and_state_match_constitutive_response() {
        use fs_matdb::{NormalizedMaterialCardPack, QueryPoint};
        use fs_material::state_point::{
            MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
            resolve_interface_state_point, resolve_stress_tensor_state_point,
        };
        use fs_material::{SmallStrainLaw, elastic::IsotropicElastic, tensor};
        let temperature = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let point = QueryPoint::new()
            .with_quantity("T", temperature, 300.0)
            .unwrap();
        let law = IsotropicElastic::new(1200.0, 0.25, 0.1).unwrap();
        let stress = law.stress(&[-0.01, -0.02, -0.03, -0.004, 0.006, -0.008], &());
        let q = [[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]];
        let rotated = tensor::rotate(&stress, &q);
        for profile in [MATERIAL_PROFILE, INTERFACE_PROFILE] {
            for notation in ["tensor", "engineering", "mandel"] {
                for order in ["xx-yy-zz-xy-yz-zx", "xx-yy-zz-yz-zx-xy"] {
                    let mut source_hashes = BTreeSet::new();
                    for unit in ["Pa", "kPa"] {
                        let (manifest, source, keys) =
                            stress_fixture(profile, notation, order, unit);
                        let (path, _) = write_fixture(&manifest, &source);
                        let output = compile_manifest(&path).unwrap();
                        let interface = (profile == INTERFACE_PROFILE)
                            .then(|| NormalizedInterfacePack::from_bytes(&output.bytes).unwrap());
                        let pack = match &interface {
                            Some(value) => {
                                assert_eq!(value.compiler(), STRESS_INTERFACE_COMPILER_ID);
                                value.claims_pack().clone()
                            }
                            None => {
                                let value = NormalizedPack::from_bytes(&output.bytes).unwrap();
                                assert_eq!(value.compiler(), STRESS_COMPILER_ID);
                                value
                            }
                        };
                        assert_eq!(pack.schema_version(), 7);
                        assert!(
                            source_hashes.insert(pack.content_hash()),
                            "source unit spelling retains distinct provenance"
                        );
                        let material = NormalizedMaterialCardPack::new(
                            MaterialStateId {
                                chemistry: "synthetic".into(),
                                phase: "solid".into(),
                                process: "clamped thermal stress fixture".into(),
                                revision: 0,
                            },
                            pack.clone(),
                        )
                        .unwrap();
                        let material = NormalizedMaterialCardPack::from_bytes_verified(
                            material.content_hash(),
                            &material.to_bytes(),
                        )
                        .unwrap();
                        let pins = pack
                            .claims()
                            .claims_ordered()
                            .map(|(id, claim)| (claim.key.name().to_owned(), id))
                            .collect();
                        for selection in [
                            MaterialPropertySelection::SingleClaimOnly,
                            MaterialPropertySelection::PreferObservationBacked,
                            MaterialPropertySelection::PinnedByProperty(pins),
                        ] {
                            let state = resolve_stress_tensor_state_point(
                                material.card(),
                                &point,
                                &keys,
                                selection.clone(),
                            )
                            .unwrap();
                            assert_eq!(state.basis(), keys[0].stress_component().unwrap().basis());
                            assert_eq!(state.source_tensor_identity(), ContentHash([2; 32]));
                            assert!(state.resolved().property("stress").is_none());
                            let positions = if order == "xx-yy-zz-xy-yz-zx" {
                                [0, 1, 2, 3, 4, 5]
                            } else {
                                [0, 1, 2, 4, 5, 3]
                            };
                            for (i, key) in keys.iter().enumerate() {
                                let scale = if notation == "mandel" && i >= 3 {
                                    core::f64::consts::SQRT_2
                                } else {
                                    1.0
                                };
                                assert!(
                                    (state.stress_pa()[i] - rotated[positions[i]] * scale).abs()
                                        < 1e-11
                                );
                                let selected = state.resolved().property_by_key(key).unwrap();
                                assert_eq!(
                                    selected.requirement().stress_component(),
                                    key.stress_component()
                                );
                                let claim = pack
                                    .claims()
                                    .claim(selected.answer().receipt.selected)
                                    .unwrap();
                                assert_eq!(
                                    claim.uncertainty,
                                    UncertaintyModel::HalfWidth {
                                        half_width: 0.5,
                                        confidence: 0.95
                                    }
                                );
                                pack.claims()
                                    .verify_receipt(&selected.answer().receipt)
                                    .unwrap();
                            }
                            if let Some(interface) = &interface {
                                let mut requirements: Vec<_> = keys
                                    .iter()
                                    .map(|key| {
                                        ScalarPropertyRequirement::try_with_key(
                                            key,
                                            ScalarAdmissibility::Finite,
                                        )
                                        .unwrap()
                                    })
                                    .collect();
                                let first = resolve_interface_state_point(
                                    interface.card(),
                                    &point,
                                    &requirements,
                                    selection.clone(),
                                )
                                .unwrap();
                                requirements.reverse();
                                assert_eq!(
                                    first,
                                    resolve_interface_state_point(
                                        interface.card(),
                                        &point,
                                        &requirements,
                                        selection.clone()
                                    )
                                    .unwrap()
                                );
                                for (i, key) in keys.iter().enumerate() {
                                    assert_eq!(
                                        first.property_by_key(key).unwrap().value_si(),
                                        state.stress_pa()[i]
                                    );
                                }
                            }
                        }
                        let mut mixed = keys.clone();
                        let descriptor = keys[2].stress_component().unwrap();
                        for bad in [
                            fs_matdb::StressTensorComponent::new(
                                descriptor.basis(),
                                ContentHash([9; 32]),
                                2,
                            )
                            .unwrap(),
                            fs_matdb::StressTensorComponent::new(
                                fs_matdb::StressTensorBasis {
                                    frame: ContentHash([9; 32]),
                                    ..descriptor.basis()
                                },
                                descriptor.source_tensor(),
                                2,
                            )
                            .unwrap(),
                            fs_matdb::StressTensorComponent::new(
                                fs_matdb::StressTensorBasis {
                                    notation: if notation == "tensor" {
                                        fs_matdb::StressTensorNotation::Mandel
                                    } else {
                                        fs_matdb::StressTensorNotation::Tensor
                                    },
                                    ..descriptor.basis()
                                },
                                descriptor.source_tensor(),
                                2,
                            )
                            .unwrap(),
                            keys[1].stress_component().unwrap(),
                        ] {
                            mixed[2] = PropertyKey::new("stress", fs_qty::Pressure::DIMS)
                                .with_stress_component(bad)
                                .unwrap();
                            assert!(matches!(resolve_stress_tensor_state_point(material.card(), &point, &mixed, MaterialPropertySelection::SingleClaimOnly), Err(fs_material::state_point::MaterialStatePointError::InvalidRequirement { .. })));
                        }
                        assert!(
                            resolve_stress_tensor_state_point(
                                material.card(),
                                &QueryPoint::new()
                                    .with_quantity("T", temperature, 301.0)
                                    .unwrap(),
                                &keys,
                                MaterialPropertySelection::SingleClaimOnly
                            )
                            .is_err()
                        );
                        let bare = core::array::from_fn(|_| {
                            PropertyKey::new("stress", fs_qty::Pressure::DIMS)
                        });
                        assert!(matches!(resolve_stress_tensor_state_point(material.card(), &point, &bare, MaterialPropertySelection::SingleClaimOnly), Err(fs_material::state_point::MaterialStatePointError::InvalidRequirement { .. })));
                    }
                }
            }
        }
    }

    #[test]
    fn g0_stress_source_refuses_wrong_schema_units_context_and_missing_coordinates() {
        use fs_material::state_point::{
            MaterialPropertySelection, resolve_stress_tensor_state_point,
        };
        let (manifest, source, keys) =
            stress_fixture(MATERIAL_PROFILE, "engineering", "xx-yy-zz-xy-yz-zx", "Pa");
        let first = manifest
            .lines()
            .find(|line| line.starts_with("stress-component"))
            .unwrap();
        for (bad, code) in [
            (
                manifest.replacen(STRESS_MANIFEST_HEADER, STRAIN_MANIFEST_HEADER, 1),
                "unknown_manifest_record",
            ),
            (
                manifest.replacen("\tengineering\t", "\tunknown\t", 1),
                "invalid_stress_component",
            ),
            (
                manifest.replacen("stress-component\ts0", "stress-component\tmissing", 1),
                "unused_stress_component",
            ),
            (
                manifest.clone() + first + "\n",
                "duplicate_stress_component",
            ),
            (
                manifest.replacen(
                    &ContentHash([1; 32]).to_hex(),
                    &ContentHash([0; 32]).to_hex(),
                    1,
                ),
                "invalid_stress_component",
            ),
        ] {
            let (path, _) = write_fixture(&bad, &source);
            assert_eq!(compile_manifest(&path).unwrap_err().code, code);
        }
        let (path, _) = write_fixture(&manifest, &source.replace("\tPa\t", "\t1\t"));
        assert_eq!(
            compile_manifest(&path).unwrap_err().code,
            "invalid_stress_component"
        );
        let collision = manifest.clone()
            + &format!(
                "elastic-component\ts0\tengineering\txx-yy-zz-xy-yz-zx\tmajor-minor\t{}\t{}\t0\t0\n",
                ContentHash([1; 32]).to_hex(),
                ContentHash([2; 32]).to_hex()
            );
        let (path, _) = write_fixture(&collision, &source);
        assert_eq!(
            compile_manifest(&path).unwrap_err().code,
            "invalid_stress_component"
        );
        let missing_source = source
            .lines()
            .filter(|line| line.split('\t').nth(1) != Some("s5"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let partial = manifest
            .lines()
            .filter(|line| !line.starts_with("stress-component\ts5\t"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let (path, _) = write_fixture(&partial, &missing_source);
        let pack = NormalizedPack::from_bytes(&compile_manifest(&path).unwrap().bytes).unwrap();
        let card = fs_matdb::NormalizedMaterialCardPack::new(
            MaterialStateId {
                chemistry: "synthetic".into(),
                phase: "solid".into(),
                process: "partial".into(),
                revision: 0,
            },
            pack,
        )
        .unwrap();
        let temperature = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let point = fs_matdb::QueryPoint::new()
            .with_quantity("T", temperature, 300.0)
            .unwrap();
        assert!(matches!(
            resolve_stress_tensor_state_point(
                card.card(),
                &point,
                &keys,
                MaterialPropertySelection::SingleClaimOnly
            ),
            Err(fs_material::state_point::MaterialStatePointError::Query {
                source: fs_matdb::MatDbError::TensorContextMismatch { .. },
                ..
            })
        ));
    }

    fn strain_fixture(
        profile: &str,
        notation: &str,
        order: &str,
    ) -> (String, String, [PropertyKey; 6]) {
        let mut manifest =
            manifest(profile, true).replacen(MANIFEST_HEADER, STRAIN_MANIFEST_HEADER, 1)
                + "axis\tT\tT\tabsolute-temperature\naxis\tTref\tTref\tabsolute-temperature\n";
        let mut source = concat!("frankensim.matdb-source.v1\n",
            "observation\ttest\tsynthetic specimen\tsynthetic integrated free strain\tno empirical or integration claim\n").to_owned();
        let keys = core::array::from_fn(|index| {
            let record = format!(
                "strain-component\te{index}\t{notation}\t{order}\t{}\t{}\t{index}",
                ContentHash([1; 32]).to_hex(),
                ContentHash([2; 32]).to_hex()
            );
            use fs_matdb::{StrainTensorBasis, StrainTensorComponent, StrainTensorNotation};
            let component = StrainTensorComponent::new(
                StrainTensorBasis {
                    notation: match notation {
                        "tensor" => StrainTensorNotation::Tensor,
                        "engineering" => StrainTensorNotation::Engineering,
                        "mandel" => StrainTensorNotation::Mandel,
                        _ => panic!("unknown fixture notation {notation}"),
                    },
                    order: tensor_order(order),
                    frame: ContentHash([1; 32]),
                },
                ContentHash([2; 32]),
                u8::try_from(index).unwrap(),
            )
            .unwrap();
            manifest.push_str(&record);
            manifest.push('\n');
            let value = [0.01, -0.004, 0.002, 0.006, -0.002, 0.004][index];
            source.push_str(&format!(
                "scalar\te{index}\ttest\tstrain\t{value}\t1\tconstant\n\
                uncertainty\te{index}\tunstated\t-\t-\t-\t-\n\
                validity\te{index}\tT\t400\t400\tK\n\
                validity\te{index}\tTref\t293.15\t293.15\tK\n"
            ));
            PropertyKey::new("strain", fs_qty::Dims::NONE)
                .with_strain_component(component)
                .unwrap()
        });
        if profile == INTERFACE_PROFILE {
            source.push_str(concat!(
                "surface_a\tsynthetic-a\tsolid\tfixture\t0\tframe-a\n",
                "surface_b\tsynthetic-b\tsolid\tfixture\t0\tframe-b\n",
                "context\tdry\t-\tsynthetic environment\tsynthetic history\n"
            ));
        }
        (manifest, source, keys)
    }

    #[test]
    fn g3_strain_source_reaches_material_and_interface_state_points() {
        use fs_matdb::{NormalizedMaterialCardPack, QueryPoint};
        use fs_material::state_point::{
            MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
            resolve_interface_state_point, resolve_strain_tensor_state_point,
        };
        let temperature = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let point = QueryPoint::new()
            .with_quantity("T", temperature, 400.0)
            .unwrap()
            .with_quantity("Tref", temperature, 293.15)
            .unwrap();
        for profile in [MATERIAL_PROFILE, INTERFACE_PROFILE] {
            for notation in ["tensor", "engineering", "mandel"] {
                for order in ["xx-yy-zz-xy-yz-zx", "xx-yy-zz-yz-zx-xy"] {
                    let (manifest, source, keys) = strain_fixture(profile, notation, order);
                    let (path, _) = write_fixture(&manifest, &source);
                    let output = compile_manifest(&path).unwrap();
                    let interface = (profile == INTERFACE_PROFILE)
                        .then(|| NormalizedInterfacePack::from_bytes(&output.bytes).unwrap());
                    let pack = match &interface {
                        Some(value) => {
                            assert_eq!(value.compiler(), STRAIN_INTERFACE_COMPILER_ID);
                            value.claims_pack().clone()
                        }
                        None => {
                            let value = NormalizedPack::from_bytes(&output.bytes).unwrap();
                            assert_eq!(value.compiler(), STRAIN_COMPILER_ID);
                            value
                        }
                    };
                    assert_eq!(pack.schema_version(), 6);
                    let material = NormalizedMaterialCardPack::new(
                        MaterialStateId {
                            chemistry: "synthetic".into(),
                            phase: "solid".into(),
                            process: "integrated strain fixture".into(),
                            revision: 0,
                        },
                        pack.clone(),
                    )
                    .unwrap();
                    let material = NormalizedMaterialCardPack::from_bytes_verified(
                        material.content_hash(),
                        &material.to_bytes(),
                    )
                    .unwrap();
                    let pins = pack
                        .claims()
                        .claims_ordered()
                        .map(|(id, claim)| (claim.key.name().to_owned(), id))
                        .collect();
                    for selection in [
                        MaterialPropertySelection::SingleClaimOnly,
                        MaterialPropertySelection::PreferObservationBacked,
                        MaterialPropertySelection::PinnedByProperty(pins),
                    ] {
                        let state = resolve_strain_tensor_state_point(
                            material.card(),
                            &point,
                            &keys,
                            selection.clone(),
                        )
                        .unwrap();
                        assert_eq!(state.strain(), &[0.01, -0.004, 0.002, 0.006, -0.002, 0.004]);
                        assert_eq!(state.basis(), keys[0].strain_component().unwrap().basis());
                        assert_eq!(state.source_tensor_identity(), ContentHash([2; 32]));
                        assert_eq!(state.resolved().properties().len(), 6);
                        assert!(state.resolved().property("strain").is_none());
                        for key in &keys {
                            let property = state.resolved().property_by_key(key).unwrap();
                            assert_eq!(
                                property.requirement().strain_component(),
                                key.strain_component()
                            );
                            pack.claims()
                                .verify_receipt(&property.answer().receipt)
                                .unwrap();
                        }
                        if let Some(interface) = &interface {
                            let mut requirements: Vec<_> = keys
                                .iter()
                                .map(|key| {
                                    ScalarPropertyRequirement::try_with_key(
                                        key,
                                        ScalarAdmissibility::Finite,
                                    )
                                    .unwrap()
                                })
                                .collect();
                            let first = resolve_interface_state_point(
                                interface.card(),
                                &point,
                                &requirements,
                                selection.clone(),
                            )
                            .unwrap();
                            requirements.reverse();
                            assert_eq!(
                                first,
                                resolve_interface_state_point(
                                    interface.card(),
                                    &point,
                                    &requirements,
                                    selection.clone()
                                )
                                .unwrap()
                            );
                            for (index, key) in keys.iter().enumerate() {
                                let value = first.property_by_key(key).unwrap();
                                assert_eq!(value.value_si(), state.strain()[index]);
                                pack.claims()
                                    .verify_receipt(&value.answer().receipt)
                                    .unwrap();
                            }
                        }
                    }
                    let mut mixed = keys.clone();
                    let descriptor = keys[2].strain_component().unwrap();
                    for bad in [
                        fs_matdb::StrainTensorComponent::new(
                            descriptor.basis(),
                            ContentHash([9; 32]),
                            2,
                        )
                        .unwrap(),
                        fs_matdb::StrainTensorComponent::new(
                            fs_matdb::StrainTensorBasis {
                                frame: ContentHash([9; 32]),
                                ..descriptor.basis()
                            },
                            descriptor.source_tensor(),
                            2,
                        )
                        .unwrap(),
                        keys[1].strain_component().unwrap(),
                    ] {
                        mixed[2] = PropertyKey::new("strain", fs_qty::Dims::NONE)
                            .with_strain_component(bad)
                            .unwrap();
                        assert!(matches!(resolve_strain_tensor_state_point(material.card(),&point,&mixed,MaterialPropertySelection::SingleClaimOnly),Err(fs_material::state_point::MaterialStatePointError::InvalidRequirement { .. })));
                    }
                    assert!(
                        resolve_strain_tensor_state_point(
                            material.card(),
                            &QueryPoint::new(),
                            &keys,
                            MaterialPropertySelection::SingleClaimOnly
                        )
                        .is_err()
                    );
                    assert!(
                        resolve_strain_tensor_state_point(
                            material.card(),
                            &point.clone().with("T", 401.0).unwrap(),
                            &keys,
                            MaterialPropertySelection::SingleClaimOnly
                        )
                        .is_err()
                    );
                }
            }
        }
    }

    #[test]
    fn g0_strain_source_refuses_old_schema_bad_context_and_missing_data() {
        use fs_material::state_point::{
            MaterialPropertySelection, resolve_strain_tensor_state_point,
        };
        let (manifest, source, keys) =
            strain_fixture(MATERIAL_PROFILE, "engineering", "xx-yy-zz-xy-yz-zx");
        for bad in [
            manifest.replacen(STRAIN_MANIFEST_HEADER, TENSOR_MANIFEST_HEADER, 1),
            manifest.replacen("\tengineering\t", "\tunknown\t", 1),
            manifest.replacen("strain-component\te0", "strain-component\tmissing", 1),
            manifest.clone()
                + &manifest
                    .lines()
                    .find(|line| line.starts_with("strain-component"))
                    .unwrap()
                    .to_owned()
                + "\n",
        ] {
            let (path, _) = write_fixture(&bad, &source);
            assert!(compile_manifest(&path).is_err());
        }
        let missing_source = source
            .lines()
            .filter(|line| !line.split('\t').nth(1).is_some_and(|id| id == "e5"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let partial_manifest = manifest
            .lines()
            .filter(|line| !line.starts_with("strain-component\te5\t"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let (path, _) = write_fixture(&partial_manifest, &missing_source);
        let pack = NormalizedPack::from_bytes(&compile_manifest(&path).unwrap().bytes).unwrap();
        let card = fs_matdb::NormalizedMaterialCardPack::new(
            MaterialStateId {
                chemistry: "synthetic".into(),
                phase: "solid".into(),
                process: "partial".into(),
                revision: 0,
            },
            pack,
        )
        .unwrap();
        let temperature = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let point = fs_matdb::QueryPoint::new()
            .with_quantity("T", temperature, 400.0)
            .unwrap()
            .with_quantity("Tref", temperature, 293.15)
            .unwrap();
        assert!(matches!(
            resolve_strain_tensor_state_point(
                card.card(),
                &point,
                &keys,
                MaterialPropertySelection::SingleClaimOnly
            ),
            Err(fs_material::state_point::MaterialStatePointError::Query {
                source: fs_matdb::MatDbError::TensorContextMismatch { .. },
                ..
            })
        ));
    }

    fn elastic_fixture(profile: &str, unit: &str) -> (String, String, [[PropertyKey; 6]; 6]) {
        use fs_matdb::{
            ElasticTensorBasis, ElasticTensorComponent, ElasticTensorNotation, ElasticTensorOrder,
            ElasticTensorSymmetry,
        };
        let basis = ElasticTensorBasis {
            notation: ElasticTensorNotation::Engineering,
            order: ElasticTensorOrder::XxYyZzXyYzZx,
            frame: ContentHash([1; 32]),
        };
        let keys = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                PropertyKey::new(format!("c{i}{j}"), fs_qty::Pressure::DIMS)
                    .with_elastic_component(
                        ElasticTensorComponent::new(
                            basis,
                            ElasticTensorSymmetry::MajorMinor,
                            ContentHash([2; 32]),
                            i as u8,
                            j as u8,
                        )
                        .unwrap(),
                    )
                    .unwrap()
            })
        });
        let mut manifest =
            manifest(profile, true).replacen(MANIFEST_HEADER, TENSOR_MANIFEST_HEADER, 1)
                + "axis\tT\tT\tabsolute-temperature\n";
        let mut source = concat!("frankensim.matdb-source.v1\n",
            "observation\ttest\tsynthetic specimen\tsynthetic elastic table\tno empirical or correlation claim\n",
            "scalar\trho\ttest\tdensity\t6\tkg/m3\tconstant\n",
            "uncertainty\trho\tunstated\t-\t-\t-\t-\n",
            "validity\trho\tT\t300\t300\tK\n").to_owned();
        for i in 0..6 {
            for j in 0..6 {
                let value = if i == j { 100 + i as i32 } else { -1 };
                let value = if unit == "Pa" { value * 1000 } else { value };
                manifest.push_str(&format!("elastic-component\tc{i}{j}\tengineering\txx-yy-zz-xy-yz-zx\tmajor-minor\t{}\t{}\t{i}\t{j}\n",
                    basis.frame.to_hex(), ContentHash([2; 32]).to_hex()));
                source.push_str(&format!(
                    "scalar\tc{i}{j}\ttest\tc{i}{j}\t{value}\t{unit}\tconstant\n\
                    uncertainty\tc{i}{j}\tunstated\t-\t-\t-\t-\n\
                    validity\tc{i}{j}\tT\t300\t300\tK\n"
                ));
            }
        }
        if profile == INTERFACE_PROFILE {
            source.push_str(concat!(
                "surface_a\tsynthetic-a\tsolid\tfixture\t0\tframe-a\n",
                "surface_b\tsynthetic-b\tsolid\tfixture\t0\tframe-b\n",
                "context\tdry\t-\tsynthetic environment\tsynthetic history\n"
            ));
        }
        (manifest, source, keys)
    }

    #[test]
    fn g3_elastic_source_context_reaches_portable_cards_and_complete_state_resolution() {
        use fs_matdb::{NormalizedMaterialCardPack, QueryPoint};
        use fs_material::state_point::{
            MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
            resolve_elastic_tensor_state_point, resolve_interface_state_point,
        };
        let point = QueryPoint::new()
            .with_quantity(
                "T",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::AbsoluteTemperature,
                    ValueForm::Static,
                )),
                300.0,
            )
            .unwrap();
        for profile in [MATERIAL_PROFILE, INTERFACE_PROFILE] {
            let mut source_ids = BTreeSet::new();
            for unit in ["Pa", "kPa"] {
                let (manifest, source, keys) = elastic_fixture(profile, unit);
                let (path, _) = write_fixture(&manifest, &source);
                let output = compile_manifest(&path).unwrap();
                let interface = (profile == INTERFACE_PROFILE)
                    .then(|| NormalizedInterfacePack::from_bytes(&output.bytes).unwrap());
                let pack = match &interface {
                    Some(interface) => {
                        assert_eq!(interface.compiler(), TENSOR_INTERFACE_COMPILER_ID);
                        interface.claims_pack().clone()
                    }
                    None => {
                        let pack = NormalizedPack::from_bytes(&output.bytes).unwrap();
                        assert_eq!(pack.compiler(), TENSOR_COMPILER_ID);
                        pack
                    }
                };
                assert_eq!(pack.schema_version(), 5);
                assert!(
                    source_ids.insert(pack.source_artifact()),
                    "source unit provenance remains distinct"
                );
                let material = NormalizedMaterialCardPack::new(
                    MaterialStateId {
                        chemistry: "synthetic".into(),
                        phase: "solid".into(),
                        process: "elastic test".into(),
                        revision: 0,
                    },
                    pack.clone(),
                )
                .unwrap();
                let material = NormalizedMaterialCardPack::from_bytes_verified(
                    material.content_hash(),
                    &material.to_bytes(),
                )
                .unwrap();
                let pins = pack
                    .claims()
                    .claims_ordered()
                    .map(|(id, claim)| (claim.key.name().to_owned(), id))
                    .collect();
                for selection in [
                    MaterialPropertySelection::SingleClaimOnly,
                    MaterialPropertySelection::PreferObservationBacked,
                    MaterialPropertySelection::PinnedByProperty(pins),
                ] {
                    let state = resolve_elastic_tensor_state_point(
                        material.card(),
                        &point,
                        &keys,
                        selection.clone(),
                    )
                    .unwrap();
                    assert_eq!(state.resolved().properties().len(), 37);
                    assert_eq!(state.density_kg_m3(), 6.0);
                    assert_eq!(state.source_tensor_identity(), ContentHash([2; 32]));
                    for i in 0..6 {
                        for j in 0..6 {
                            let expected = if i == j {
                                (100 + i) as f64 * 1000.0
                            } else {
                                -1000.0
                            };
                            assert_eq!(state.stiffness_pa()[i][j], expected);
                            let property = state.resolved().property(keys[i][j].name()).unwrap();
                            assert_eq!(
                                property.requirement().elastic_component(),
                                keys[i][j].elastic_component()
                            );
                        }
                    }
                    for property in state.resolved().properties() {
                        pack.claims()
                            .verify_receipt(&property.answer().receipt)
                            .unwrap();
                    }
                    if let Some(interface) = &interface {
                        let mut requirements: Vec<_> = keys
                            .iter()
                            .flatten()
                            .map(|key| {
                                ScalarPropertyRequirement::try_with_key(
                                    key,
                                    ScalarAdmissibility::Finite,
                                )
                                .unwrap()
                            })
                            .collect();
                        requirements.push(
                            ScalarPropertyRequirement::try_new(
                                "density",
                                fs_qty::Density::DIMS,
                                ScalarAdmissibility::StrictlyPositive,
                            )
                            .unwrap(),
                        );
                        let resolved = resolve_interface_state_point(
                            interface.card(),
                            &point,
                            &requirements,
                            selection,
                        )
                        .unwrap();
                        assert_eq!(resolved.properties().len(), 37);
                        assert_eq!(
                            resolved
                                .property("c03")
                                .unwrap()
                                .requirement()
                                .elastic_component(),
                            keys[0][3].elastic_component()
                        );
                    }
                }
                let mut wrong = keys.clone();
                wrong[0][3] = PropertyKey::new("c03", fs_qty::Pressure::DIMS);
                assert!(
                    resolve_elastic_tensor_state_point(
                        material.card(),
                        &point,
                        &wrong,
                        MaterialPropertySelection::SingleClaimOnly
                    )
                    .is_err()
                );
                let original = keys[0][0].elastic_component().unwrap();
                for (basis, source_tensor) in [
                    (
                        fs_matdb::ElasticTensorBasis {
                            frame: ContentHash([7; 32]),
                            ..original.basis()
                        },
                        original.source_tensor(),
                    ),
                    (original.basis(), ContentHash([7; 32])),
                    (
                        fs_matdb::ElasticTensorBasis {
                            notation: fs_matdb::ElasticTensorNotation::Tensor,
                            ..original.basis()
                        },
                        original.source_tensor(),
                    ),
                ] {
                    let mut mixed = keys.clone();
                    mixed[0][0] = PropertyKey::new("c00", fs_qty::Pressure::DIMS)
                        .with_elastic_component(
                            fs_matdb::ElasticTensorComponent::new(
                                basis,
                                original.symmetry(),
                                source_tensor,
                                0,
                                0,
                            )
                            .unwrap(),
                        )
                        .unwrap();
                    assert!(
                        resolve_elastic_tensor_state_point(
                            material.card(),
                            &point,
                            &mixed,
                            MaterialPropertySelection::SingleClaimOnly
                        )
                        .is_err()
                    );
                }
                let mut wrong = keys.clone();
                wrong[0].swap(3, 4);
                assert!(
                    resolve_elastic_tensor_state_point(
                        material.card(),
                        &point,
                        &wrong,
                        MaterialPropertySelection::SingleClaimOnly
                    )
                    .is_err()
                );
                assert!(
                    resolve_elastic_tensor_state_point(
                        material.card(),
                        &point.clone().with("T", 301.0).unwrap(),
                        &keys,
                        MaterialPropertySelection::SingleClaimOnly
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn g0_elastic_source_refuses_unknown_conventions_and_incomplete_tensor_queries() {
        use fs_material::state_point::{
            MaterialPropertySelection, resolve_elastic_tensor_state_point,
        };
        let (manifest, source, keys) = elastic_fixture(MATERIAL_PROFILE, "Pa");
        for malformed in [
            manifest.replacen("\tengineering\t", "\tunknown\t", 1),
            manifest.replacen("\tmajor-minor\t", "\tunknown\t", 1),
            manifest.replacen("\t0\t0\n", "\t6\t0\n", 1),
            manifest.replacen(
                &ContentHash([1; 32]).to_hex(),
                &ContentHash([0; 32]).to_hex(),
                1,
            ),
            manifest.replacen(TENSOR_MANIFEST_HEADER, SAMPLE_MANIFEST_HEADER, 1),
        ] {
            let (path, _) = write_fixture(&malformed, &source);
            assert!(fs_matdb::compiler::read_manifest(&path).is_err());
        }
        let (path, _) = write_fixture(
            &manifest,
            &source.replace("\tc00\t100000\tPa", "\tc00\t100000\tkg/m3"),
        );
        assert_eq!(
            compile_manifest(&path).unwrap_err().code,
            "invalid_elastic_component"
        );
        let (path, _) = write_fixture(
            &(manifest.clone()
                + &manifest
                    .lines()
                    .find(|line| line.starts_with("elastic-component\tc00\t"))
                    .unwrap()
                    .to_owned()
                + "\n"),
            &source,
        );
        assert_eq!(
            compile_manifest(&path).unwrap_err().code,
            "duplicate_elastic_component"
        );
        // A partial source table is useful data, but cannot become a complete law.
        let partial_manifest = manifest
            .lines()
            .filter(|line| !line.starts_with("elastic-component\tc00\t"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let partial_source = source
            .lines()
            .filter(|line| {
                !line.starts_with("scalar\tc00\t")
                    && !line.starts_with("uncertainty\tc00\t")
                    && !line.starts_with("validity\tc00\t")
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let (path, _) = write_fixture(&partial_manifest, &partial_source);
        let output = compile_manifest(&path).unwrap();
        let pack = NormalizedPack::from_bytes(&output.bytes).unwrap();
        let card = fs_matdb::MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic".into(),
                phase: "solid".into(),
                process: "partial".into(),
                revision: 0,
            },
            pack.claims().clone(),
            Vec::new(),
        )
        .unwrap();
        let point = fs_matdb::QueryPoint::new()
            .with_quantity(
                "T",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::AbsoluteTemperature,
                    ValueForm::Static,
                )),
                300.0,
            )
            .unwrap();
        assert!(
            resolve_elastic_tensor_state_point(
                &card,
                &point,
                &keys,
                MaterialPropertySelection::SingleClaimOnly
            )
            .is_err()
        );
    }

    #[test]
    fn g3_sparse_samples_reach_material_interface_state_and_replay_without_filling_holes() {
        use fs_matdb::{EvaluationDecision, MatDbError, QueryPoint, SelectionPolicy};
        use fs_material::state_point::{
            MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
            resolve_interface_state_point, resolve_material_state_point,
        };
        let quantity = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
        let point = |t, f| {
            QueryPoint::new()
                .with_quantity("T", quantity(QuantityKind::AbsoluteTemperature), t)
                .unwrap()
                .with_quantity(
                    "f",
                    quantity(QuantityKind::Frequency(FrequencyConvention::Cyclic)),
                    f,
                )
                .unwrap()
        };
        let key = PropertyKey::new("response", Dims::NONE);
        let requirement =
            ScalarPropertyRequirement::try_with_key(&key, ScalarAdmissibility::Finite).unwrap();
        for profile in [MATERIAL_PROFILE, INTERFACE_PROFILE] {
            let source = if profile == INTERFACE_PROFILE {
                SPARSE_SAMPLES.to_owned()
                    + concat!(
                        "surface_a\tsynthetic-a\tsolid\tfixture\t1\tframe-a\n",
                        "surface_b\tsynthetic-b\tsolid\tfixture\t1\tframe-b\n",
                        "context\tdry\t-\tsynthetic environment\tsynthetic history\n",
                    )
            } else {
                SPARSE_SAMPLES.to_owned()
            };
            let (path, _) = write_fixture(&sample_manifest(profile), &source);
            let output = compile_manifest(&path).unwrap();
            let interface = (profile == INTERFACE_PROFILE)
                .then(|| NormalizedInterfacePack::from_bytes(&output.bytes).unwrap());
            let pack = match &interface {
                Some(interface) => {
                    assert_eq!(interface.to_bytes(), output.bytes);
                    assert_eq!(interface.compiler(), SAMPLE_INTERFACE_COMPILER_ID);
                    interface.claims_pack().clone()
                }
                None => {
                    let pack = NormalizedPack::from_bytes(&output.bytes).unwrap();
                    assert_eq!(pack.to_bytes(), output.bytes);
                    assert_eq!(pack.compiler(), SAMPLE_COMPILER_ID);
                    pack
                }
            };
            assert_eq!(
                pack.schema_version(),
                3,
                "existing typed point domains need no new wire shape"
            );
            assert_eq!(pack.claims().claims_for("response").len(), 2);
            let card = fs_matdb::MaterialCard::assemble(
                MaterialStateId {
                    chemistry: "synthetic".into(),
                    phase: "solid".into(),
                    process: "sparse test".into(),
                    revision: 0,
                },
                pack.claims().clone(),
                Vec::new(),
            )
            .unwrap();
            for (t, f, expected) in [(300.0, 2.0, 10.0), (400.0, 4.0, 20.0)] {
                let query = point(t, f);
                let answer = pack
                    .claims()
                    .query_typed(&key, &query, SelectionPolicy::SingleClaimOnly)
                    .unwrap();
                assert_eq!(answer.evidence.value.value, expected);
                assert_eq!(
                    answer.evidence.value.uncertainty,
                    UncertaintyModel::Unstated
                );
                assert_eq!(answer.receipt.decision, EvaluationDecision::ExactScalar);
                let bytes = answer.receipt.to_bytes().unwrap();
                let receipt = fs_matdb::PropertyUsageReceipt::from_bytes_verified(
                    &bytes,
                    answer.receipt.content_hash(),
                )
                .unwrap();
                pack.claims().verify_receipt(&receipt).unwrap();
                let state = resolve_material_state_point(
                    &card,
                    &query,
                    std::slice::from_ref(&requirement),
                    MaterialPropertySelection::SingleClaimOnly,
                )
                .unwrap();
                assert_eq!(state.properties()[0].value_si(), expected);
                assert_eq!(state.properties()[0].answer().receipt, receipt);
                if let Some(interface) = &interface {
                    let state = resolve_interface_state_point(
                        interface.card(),
                        &query,
                        std::slice::from_ref(&requirement),
                        MaterialPropertySelection::SingleClaimOnly,
                    )
                    .unwrap();
                    assert_eq!(state.properties()[0].value_si(), expected);
                    assert_eq!(state.properties()[0].answer().receipt, receipt);
                }
                for missing in [
                    point(300.0, 4.0),
                    point(400.0, 2.0),
                    point(350.0, 3.0),
                    point(500.0, 5.0),
                ] {
                    assert!(matches!(
                        pack.claims()
                            .query_typed(&key, &missing, SelectionPolicy::SingleClaimOnly),
                        Err(MatDbError::NoClaimInDomain { .. })
                    ));
                    assert!(matches!(
                        pack.claims()
                            .query_pinned_typed(&key, &missing, receipt.selected),
                        Err(MatDbError::NoClaimInDomain { .. })
                    ));
                    assert!(
                        resolve_material_state_point(
                            &card,
                            &missing,
                            std::slice::from_ref(&requirement),
                            MaterialPropertySelection::SingleClaimOnly
                        )
                        .is_err()
                    );
                    if let Some(interface) = &interface {
                        assert!(
                            resolve_interface_state_point(
                                interface.card(),
                                &missing,
                                std::slice::from_ref(&requirement),
                                MaterialPropertySelection::SingleClaimOnly
                            )
                            .is_err()
                        );
                    }
                }
                let other_sample = if t == 300.0 {
                    point(400.0, 4.0)
                } else {
                    point(300.0, 2.0)
                };
                assert!(matches!(
                    pack.claims()
                        .query_pinned_typed(&key, &other_sample, receipt.selected),
                    Err(MatDbError::PinnedClaimOutOfDomain { .. })
                ));
                let mut forged = receipt;
                forged.query_point = point(300.0, 4.0)
                    .axes()
                    .iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect();
                assert!(pack.claims().verify_receipt(&forged).is_err());
            }
            let joint = pack
                .query_joint_typed(
                    &[key.clone(), PropertyKey::new("loss", Dims::NONE)],
                    &point(300.0, 2.0),
                    SelectionPolicy::SingleClaimOnly,
                )
                .unwrap();
            assert!(matches!(
                joint.receipt.correlation,
                fs_matdb::JointCorrelation::Unknown {
                    reason: fs_matdb::CorrelationUnknownReason::NoBlock
                }
            ));
            pack.verify_joint_receipt(&joint.receipt).unwrap();
            assert!(matches!(
                pack.claims().query(
                    "absent",
                    &point(300.0, 2.0),
                    SelectionPolicy::SingleClaimOnly
                ),
                Err(MatDbError::UnknownProperty { .. })
            ));
            assert!(matches!(
                pack.claims()
                    .query("loss", &point(400.0, 4.0), SelectionPolicy::SingleClaimOnly),
                Err(MatDbError::NoClaimInDomain { .. })
            ));
            let wrong_kind = point(300.0, 2.0)
                .with_quantity("T", quantity(QuantityKind::TemperatureDifference), 300.0)
                .unwrap();
            assert!(matches!(
                pack.claims()
                    .query_typed(&key, &wrong_kind, SelectionPolicy::SingleClaimOnly),
                Err(MatDbError::AxisQuantityMismatch { .. })
            ));
        }
    }

    #[test]
    fn g1_nasa_seed_compiles_into_the_actual_thermoelastic_state_resolver() {
        use fs_material::state_point::{
            MaterialPropertySelection, resolve_isotropic_thermoelastic_state_point,
        };
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../data/matdb/seed-v1/aluminum-2024-t3-nasa-tn-d6448/manifest.tsv");
        let compiled = compile_manifest(&path).unwrap();
        let pack = NormalizedPack::from_bytes(&compiled.bytes).unwrap();
        let card = fs_matdb::MaterialCard::assemble(
            MaterialStateId {
                chemistry: "aluminum-2024".to_owned(),
                phase: "solid".to_owned(),
                process: "T3; NASA TN D-6448".to_owned(),
                revision: 0,
            },
            pack.claims().clone(),
            Vec::new(),
        )
        .unwrap();
        let temperature = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let point = fs_matdb::QueryPoint::new()
            .with_quantity("T", temperature, 300.0)
            .unwrap();
        let state = resolve_isotropic_thermoelastic_state_point(
            &card,
            &point,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        let law = state.law();
        assert_eq!(
            (law.rho, law.e, law.cp, law.conductivity, law.t0),
            (2705.0, 72_400_000_000.0, 840.0, 126.0, 300.0)
        );
        assert!((law.alpha_t - 23e-6).abs() < 1e-18);
        assert_eq!(state.poisson_ratio(), 0.33);
        assert_eq!(state.resolved().properties().len(), 6);
        for property in state.resolved().properties() {
            assert_eq!(
                property.answer().evidence.value.uncertainty,
                UncertaintyModel::Unstated
            );
            card.claims()
                .verify_receipt(&property.answer().receipt)
                .unwrap();
        }
        assert!(
            resolve_isotropic_thermoelastic_state_point(
                &card,
                &fs_matdb::QueryPoint::new()
                    .with_quantity("T", temperature, 301.0)
                    .unwrap(),
                MaterialPropertySelection::SingleClaimOnly
            )
            .is_err()
        );
        let omega = 1000.0;
        let thickness: f64 = 0.002;
        let relaxation_time =
            thickness.powi(2) * 2705.0 * 840.0 / (core::f64::consts::PI.powi(2) * 126.0);
        let x = omega * relaxation_time;
        let expected = 72.4e9 * (23e-6_f64).powi(2) * 300.0 / (2705.0 * 840.0) * x / (1.0 + x * x);
        assert!((law.loss_factor(omega, thickness) / expected - 1.0).abs() < 1e-12);
    }

    #[test]
    fn source_input_export_paths_are_explicit_and_cannot_replace_the_manifest_or_pack() {
        let root = Path::new("/original-project");
        let args = [
            "--manifest",
            "manifest.tsv",
            "--out",
            "new.pack",
            "--source-inputs",
            "original-inputs.json",
        ]
        .map(str::to_string);
        let (manifest, pack, state, inputs, models, species) =
            parse_cli(root, &args).expect("distinct paths");
        assert!(models.is_none() && species.is_none());
        assert_eq!(manifest, root.join("manifest.tsv"));
        assert_eq!(pack, root.join("new.pack"));
        assert!(state.is_none());
        assert_eq!(inputs, Some(root.join("original-inputs.json")));
        for target in ["manifest.tsv", "new.pack"] {
            let mut conflicting = args.clone();
            conflicting[5] = target.to_string();
            assert_eq!(
                parse_cli(root, &conflicting).unwrap_err().code,
                "invalid_cli"
            );
        }
        let mut duplicate = args.to_vec();
        duplicate.extend(["--source-inputs".to_string(), "other.json".to_string()]);
        assert_eq!(parse_cli(root, &duplicate).unwrap_err().code, "invalid_cli");
    }
}
