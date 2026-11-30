//! Integration tests for `fs_project::kitchen_compile` (KM6.3).
//!
//! Exercises the live bridge from `data/matdb/kitchen-v1/foods/` packs and
//! `fs_scenario::kitchen::KitchenAssembly` to `CompiledKitchenBundle`:
//! 1. Valid compilation with live `kitchen-v1` food cards -> deterministic
//!    BLAKE3 assembly hash, valid epoch plan, and intersected `ValidityDomain`.
//! 2. Law V-L16 OEM brand leak refusals across assembly and inner identifiers.
//! 3. Missing matdb card (with ranked Decalogue P10 closest-card suggestions),
//!    BLAKE3 digest mismatch, out-of-`ValidityDomain` batch temperature, and
//!    disjoint multi-pack validity domain refusals.
//! 4. Byte-exact canonical RFC 8259 JSON determinism across repeated runs and
//!    JSON roundtrips.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, MODEL_PACK_TARGET_BASIS,
    ModelNormalizationReceipt, ModelNormalizationTarget, NormalizedModelPack, Provenance,
    ValidityBoundSide,
};
use fs_project::kitchen_compile::{KitchenCardCatalog, compile_kitchen_assembly};
use fs_qty::Dims;
use fs_qty::parse::{ParseBudget, parse_qty_with_budget};
use fs_scenario::kitchen::{
    AmbientClimate, CavityClass, CookwareVessel, CulinaryGesture, CulinaryGestureKind,
    DiagnosticSeverity, ElectricalCircuitSpec, ElectricalPhase, EpochTransitionKind,
    ExhaustHoodSpec, FixedShellLayer, FixtureInstance, GestureTrigger, HeatingSourceKind, HoodType,
    HotelPanSize, InitialFoodBatch, KITCHEN_ASSEMBLY_SCHEMA_VERSION, KitchenAssembly,
    VesselMaterial, assert_wire_oem_clean,
};

const SOURCE_ENVELOPE_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-envelope.v1";
const SOURCE_FILE_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-file.v1";
const SOURCE_LITERAL_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-literal.v1";
const CONSTITUTIVE_COMPILER_ID: &str = "frankensim-matdb-constitutive-model-pack-compiler-v1";
const QTY_BUDGET: ParseBudget = ParseBudget::new(256, 32, 64, 256);

struct ParsedManifest {
    pack_id: String,
    redistribution_terms: String,
    citation: String,
    license: String,
    source_file: String,
    profile: String,
}

struct ParsedQty {
    value: f64,
    dims: Dims,
    scale: f64,
    offset: f64,
    unit: String,
    literal_hash: ContentHash,
}

struct ModelMeta {
    law: String,
    law_version: u32,
    state_version: u32,
    initial: InitialStatePolicy,
    bounded: bool,
}

type ConstitutiveTables = (
    BTreeMap<String, ModelMeta>,
    BTreeMap<(String, String), ParsedQty>,
    BTreeMap<(String, String), (ParsedQty, ParsedQty)>,
);

fn kitchen_v1_foods_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("matdb")
        .join("kitchen-v1")
        .join("foods")
}

fn positive_zero(value: f64) -> f64 {
    if value.to_bits() == (-0.0_f64).to_bits() {
        0.0
    } else {
        value
    }
}

fn parse_source_f64(raw: &str) -> Result<f64, String> {
    let value = raw
        .parse::<f64>()
        .map_err(|_| format!("invalid f64 token {raw:?}"))?;
    if !value.is_finite() {
        return Err(format!("non-finite f64 token {raw:?}"));
    }
    Ok(positive_zero(value))
}

fn unit_transform(unit: &str) -> Result<(Dims, f64, f64), String> {
    if unit == "1" {
        return Ok((Dims::NONE, 1.0, 0.0));
    }
    let zero = parse_qty_with_budget(&format!("0 {unit}"), QTY_BUDGET)
        .map_err(|e| format!("fs-qty refused unit {unit:?}: {e}"))?;
    let one = parse_qty_with_budget(&format!("1 {unit}"), QTY_BUDGET)
        .map_err(|e| format!("fs-qty refused unit {unit:?}: {e}"))?;
    if zero.dims != one.dims {
        return Err(format!("unstable unit dimensions for {unit:?}"));
    }
    let scale = one.value - zero.value;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!("invalid unit scale for {unit:?}"));
    }
    Ok((zero.dims, scale, positive_zero(zero.value)))
}

fn parse_quantity(number: &str, unit: &str, require_linear: bool) -> Result<ParsedQty, String> {
    let source_value = parse_source_f64(number)?;
    let (dims, scale, offset) = unit_transform(unit)?;
    if require_linear && offset.to_bits() != 0 {
        return Err(format!(
            "affine unit {unit:?} is forbidden on linear parameters"
        ));
    }
    let value = positive_zero(source_value * scale + offset);
    let mut literal_payload = Vec::new();
    literal_payload.extend_from_slice(number.as_bytes());
    literal_payload.push(b'\t');
    literal_payload.extend_from_slice(unit.as_bytes());
    Ok(ParsedQty {
        value,
        dims,
        scale,
        offset,
        unit: unit.to_string(),
        literal_hash: hash_domain(SOURCE_LITERAL_DOMAIN, &literal_payload),
    })
}

fn parse_manifest(text: &str) -> Result<ParsedManifest, String> {
    let mut lines = text.lines();
    if lines.next() != Some("frankensim.matdb-manifest.v1") {
        return Err("manifest must begin with frankensim.matdb-manifest.v1".to_string());
    }
    let (mut pack_id, mut terms, mut citation, mut license, mut source) =
        (None, None, None, None, None);
    for (idx, line) in lines.enumerate() {
        let fields: Vec<&str> = line.split('\t').collect();
        match fields.first().copied() {
            Some("pack_id") if fields.len() == 2 => pack_id = Some(fields[1].to_string()),
            Some("redistribution") if fields.len() == 3 && fields[1] == "permitted" => {
                terms = Some(fields[2].to_string());
            }
            Some("citation") if fields.len() == 2 => citation = Some(fields[1].to_string()),
            Some("license") if fields.len() == 2 => license = Some(fields[1].to_string()),
            Some("source") if fields.len() == 4 => {
                source = Some((fields[2].to_string(), fields[3].to_string()));
            }
            _ => return Err(format!("invalid manifest record at line {}", idx + 2)),
        }
    }
    let (source_file, profile) = source.ok_or_else(|| "missing source record".to_string())?;
    Ok(ParsedManifest {
        pack_id: pack_id.ok_or_else(|| "missing pack_id".to_string())?,
        redistribution_terms: terms
            .ok_or_else(|| "missing permitted redistribution".to_string())?,
        citation: citation.ok_or_else(|| "missing citation".to_string())?,
        license: license.ok_or_else(|| "missing license".to_string())?,
        source_file,
        profile,
    })
}

fn parse_constitutive_source(text: &str) -> Result<ConstitutiveTables, String> {
    let mut lines = text.lines();
    if lines.next() != Some("frankensim.constitutive-source.v1") {
        return Err("constitutive source must begin with frankensim.constitutive-source.v1".into());
    }
    let mut models = BTreeMap::new();
    let mut params = BTreeMap::new();
    let mut axes = BTreeMap::new();
    for (idx, line) in lines.enumerate() {
        let ln = idx + 2;
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "model" if f.len() == 7 => {
                let law_version = f[3]
                    .parse::<u32>()
                    .map_err(|_| format!("bad version:{ln}"))?;
                let state_version = f[4].parse::<u32>().map_err(|_| format!("bad state:{ln}"))?;
                let initial = match f[5] {
                    "zero" => InitialStatePolicy::ZeroInternalState,
                    "declared" => InitialStatePolicy::RequiresDeclaredState,
                    _ => return Err(format!("bad initial policy at line {ln}")),
                };
                let bounded = match f[6] {
                    "bounded" => true,
                    "unconstrained" => false,
                    _ => return Err(format!("bad validity policy at line {ln}")),
                };
                models.insert(
                    f[1].to_string(),
                    ModelMeta {
                        law: f[2].to_string(),
                        law_version,
                        state_version,
                        initial,
                        bounded,
                    },
                );
            }
            "parameter" if f.len() == 5 => {
                let qty = parse_quantity(f[3], f[4], true)?;
                params.insert((f[1].to_string(), f[2].to_string()), qty);
            }
            "validity" if f.len() == 6 => {
                let lo = parse_quantity(f[3], f[5], false)?;
                let hi = parse_quantity(f[4], f[5], false)?;
                axes.insert((f[1].to_string(), f[2].to_string()), (lo, hi));
            }
            _ => {
                return Err(format!(
                    "unknown or malformed constitutive record at line {ln}"
                ));
            }
        }
    }
    Ok((models, params, axes))
}

fn compile_constitutive_text(
    manifest_text: &str,
    source_text: &str,
) -> Result<NormalizedModelPack, String> {
    let manifest = parse_manifest(manifest_text)?;
    if manifest.profile != "constitutive-v1" {
        return Err(format!(
            "expected constitutive-v1, got {}",
            manifest.profile
        ));
    }
    let (models, params, axes) = parse_constitutive_source(source_text)?;
    let source_hash = hash_domain(SOURCE_FILE_DOMAIN, source_text.as_bytes());
    let mut envelope = Vec::new();
    envelope.extend_from_slice(manifest_text.as_bytes());
    envelope.extend_from_slice(&source_hash.0);
    let artifact = hash_domain(SOURCE_ENVELOPE_DOMAIN, &envelope);

    let mut cards = Vec::new();
    let mut receipts = Vec::new();
    for (id, meta) in models {
        let mut validity = ValidityDomain::unconstrained();
        let mut model_axes = Vec::new();
        for ((m, axis), (lo, hi)) in &axes {
            if m == &id {
                validity = validity.with(axis, lo.value, hi.value);
                model_axes.push((axis, lo, hi));
            }
        }
        if meta.bounded == model_axes.is_empty() {
            return Err(format!("model {id}: bounded/axes mismatch"));
        }
        let fields: BTreeMap<String, LawParameter> = params
            .iter()
            .filter(|((m, _), _)| m == &id)
            .map(|((_, name), qty)| {
                (
                    name.clone(),
                    LawParameter {
                        value: qty.value,
                        dims: qty.dims,
                    },
                )
            })
            .collect();
        let card = ConstitutiveModelCard {
            law: LawId(meta.law),
            law_version: meta.law_version,
            parameters: fields,
            state_schema_version: meta.state_version,
            initial_state: meta.initial,
            validity,
            sources: BTreeSet::from([artifact, source_hash])
                .into_iter()
                .collect(),
            provenance: Provenance {
                source: format!("{} [model:{id}]", manifest.citation),
                license: manifest.license.clone(),
                artifact: Some(artifact),
            },
        };
        card.validate().map_err(|e| e.to_string())?;
        let card_hash = card.content_hash();
        for ((m, name), qty) in &params {
            if m == &id {
                receipts.push(ModelNormalizationReceipt::new(
                    ModelNormalizationTarget::Parameter {
                        model: card_hash,
                        parameter: name.clone(),
                    },
                    qty.literal_hash,
                    qty.dims,
                    qty.scale,
                    qty.offset,
                    qty.unit.clone(),
                    MODEL_PACK_TARGET_BASIS,
                    None,
                    None,
                ));
            }
        }
        for (axis, lo, hi) in model_axes {
            for (side, qty) in [
                (ValidityBoundSide::Lower, lo),
                (ValidityBoundSide::Upper, hi),
            ] {
                receipts.push(ModelNormalizationReceipt::new(
                    ModelNormalizationTarget::ValidityBound {
                        model: card_hash,
                        axis: axis.clone(),
                        side,
                    },
                    qty.literal_hash,
                    qty.dims,
                    qty.scale,
                    qty.offset,
                    qty.unit.clone(),
                    MODEL_PACK_TARGET_BASIS,
                    None,
                    None,
                ));
            }
        }
        cards.push(card);
    }

    NormalizedModelPack::new(
        manifest.pack_id,
        CONSTITUTIVE_COMPILER_ID,
        artifact,
        manifest.redistribution_terms,
        cards,
        receipts,
    )
    .map_err(|e| e.to_string())
}

fn load_live_food_pack(slug: &str) -> NormalizedModelPack {
    let dir = kitchen_v1_foods_dir().join(slug);
    let manifest_text = fs::read_to_string(dir.join("manifest.tsv"))
        .unwrap_or_else(|e| panic!("failed to read {}/manifest.tsv: {e}", dir.display()));
    let manifest = parse_manifest(&manifest_text).expect("valid kitchen-v1 manifest");
    let source_text = fs::read_to_string(dir.join(&manifest.source_file))
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()));
    let pack = compile_constitutive_text(&manifest_text, &source_text)
        .unwrap_or_else(|e| panic!("failed to compile kitchen-v1 food pack {slug}: {e}"));
    let roundtrip = NormalizedModelPack::from_bytes_verified(pack.content_hash(), &pack.to_bytes())
        .expect("verified pack binary roundtrip");
    assert_eq!(roundtrip.content_hash(), pack.content_hash());
    pack
}

fn synthetic_hex_digest(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn build_valid_assembly(ribeye_digest: &str, salmon_digest: &str) -> KitchenAssembly {
    let mut combi = FixtureInstance {
        fixture_id: "combi-1".to_string(),
        archetype_id: "ARCH-COMBI-10PAN-ELEC".to_string(),
        cavity_class: Some(CavityClass::CombiOven),
        heating_source: HeatingSourceKind::ElectricResistance,
        x_mm: 1_000.0,
        y_mm: 800.0,
        width_mm: 900.0,
        depth_mm: 850.0,
        height_mm: 1_050.0,
        rated_power_w: 13_500.0,
        circuit_id: Some("ckt-3ph-50a".to_string()),
        gas_header_id: None,
        hob_diameter_mm: None,
        rack_pitch_mm: Some(110.0),
        cavity_width_mm: Some(560.0),
        cavity_depth_mm: Some(360.0),
        cavity_height_mm: Some(720.0),
        matdb_card_digests: BTreeMap::from([("liner".to_string(), synthetic_hex_digest('1'))]),
        si_parameters: BTreeMap::from([("thermal_mass_j_per_k".to_string(), 42_000.0)]),
    };
    combi
        .si_parameters
        .insert("fan_efficiency".to_string(), 0.72);

    let induction = FixtureInstance {
        fixture_id: "ind-1".to_string(),
        archetype_id: "ARCH-INDUCTION-HOB-3500W".to_string(),
        cavity_class: None,
        heating_source: HeatingSourceKind::InductionCoil,
        x_mm: 2_100.0,
        y_mm: 800.0,
        width_mm: 600.0,
        depth_mm: 650.0,
        height_mm: 900.0,
        rated_power_w: 3_500.0,
        circuit_id: Some("ckt-1ph-30a".to_string()),
        gas_header_id: None,
        hob_diameter_mm: Some(280.0),
        rack_pitch_mm: None,
        cavity_width_mm: None,
        cavity_depth_mm: None,
        cavity_height_mm: None,
        matdb_card_digests: BTreeMap::from([("coil".to_string(), synthetic_hex_digest('2'))]),
        si_parameters: BTreeMap::from([("coil_efficiency".to_string(), 0.88)]),
    };

    KitchenAssembly {
        schema_version: KITCHEN_ASSEMBLY_SCHEMA_VERSION,
        assembly_id: "kitchen-project-compile-bridge-v1".to_string(),
        shell: FixedShellLayer {
            width_mm: 6_000.0,
            depth_mm: 4_500.0,
            ceiling_height_mm: 3_000.0,
            wall_u_value_w_m2_k: 0.45,
            slab_temp_k: 293.15,
        },
        ambient: AmbientClimate::from_elevation(0.0, 297.15, 0.45)
            .expect("valid sea-level climate"),
        hoods: vec![ExhaustHoodSpec {
            hood_id: "hood-main".to_string(),
            hood_type: HoodType::TypeI,
            x_min_mm: 500.0,
            y_min_mm: 500.0,
            x_max_mm: 3_500.0,
            y_max_mm: 2_000.0,
            canopy_height_mm: 2_100.0,
            exhaust_cfm: 1_800.0,
            makeup_air_fraction: 0.85,
        }],
        circuits: vec![
            ElectricalCircuitSpec {
                circuit_id: "ckt-3ph-50a".to_string(),
                voltage_v: 208.0,
                breaker_amps: 50.0,
                phases: ElectricalPhase::ThreePhase,
            },
            ElectricalCircuitSpec {
                circuit_id: "ckt-1ph-30a".to_string(),
                voltage_v: 240.0,
                breaker_amps: 30.0,
                phases: ElectricalPhase::SinglePhase,
            },
        ],
        gas_headers: Vec::new(),
        fixtures: vec![combi, induction],
        walk_ins: Vec::new(),
        carriers: Vec::new(),
        vessels: vec![
            CookwareVessel {
                vessel_id: "pan-ribeye".to_string(),
                material: VesselMaterial::StainlessCladMagnetic,
                form: HotelPanSize::Full2In,
                diameter_or_width_mm: 325.0,
                length_mm: 530.0,
                height_mm: 65.0,
                wall_thickness_mm: 1.2,
                empty_mass_kg: 1.85,
                lidded: false,
                matdb_card_digest: synthetic_hex_digest('3'),
            },
            CookwareVessel {
                vessel_id: "pan-salmon".to_string(),
                material: VesselMaterial::PtfeCoatedStainless,
                form: HotelPanSize::RoundSkillet,
                diameter_or_width_mm: 280.0,
                length_mm: 280.0,
                height_mm: 55.0,
                wall_thickness_mm: 3.0,
                empty_mass_kg: 1.4,
                lidded: false,
                matdb_card_digest: synthetic_hex_digest('4'),
            },
        ],
        batches: vec![
            InitialFoodBatch {
                batch_id: "batch-ribeye".to_string(),
                food_pack_id: "kitchen-food-beef-ribeye-steak".to_string(),
                matdb_card_digest: ribeye_digest.to_string(),
                vessel_id: "pan-ribeye".to_string(),
                mass_kg: 4.5,
                thickness_mm: 32.0,
                initial_temp_k: 277.15,
                initial_aw: 0.99,
            },
            InitialFoodBatch {
                batch_id: "batch-salmon".to_string(),
                food_pack_id: "kitchen-food-salmon-atlantic-fillet".to_string(),
                matdb_card_digest: salmon_digest.to_string(),
                vessel_id: "pan-salmon".to_string(),
                mass_kg: 2.2,
                thickness_mm: 24.0,
                initial_temp_k: 276.15,
                initial_aw: 0.99,
            },
        ],
        gestures: vec![
            CulinaryGesture {
                gesture_id: "g01-preheat-combi".to_string(),
                trigger: GestureTrigger::AtTime { time_s: 0.0 },
                kind: CulinaryGestureKind::SetCavity {
                    fixture_id: "combi-1".to_string(),
                    cavity_class: CavityClass::CombiOven,
                    setpoint_k: 473.15,
                    rh_fraction: 0.35,
                    fan_speed_fraction: 0.85,
                },
            },
            CulinaryGesture {
                gesture_id: "g02-load-ribeye".to_string(),
                trigger: GestureTrigger::AtTime { time_s: 120.0 },
                kind: CulinaryGestureKind::LoadVessel {
                    vessel_id: "pan-ribeye".to_string(),
                    fixture_id: "combi-1".to_string(),
                    batch_id: Some("batch-ribeye".to_string()),
                },
            },
            CulinaryGesture {
                gesture_id: "g03-load-salmon".to_string(),
                trigger: GestureTrigger::AtTime { time_s: 180.0 },
                kind: CulinaryGestureKind::LoadVessel {
                    vessel_id: "pan-salmon".to_string(),
                    fixture_id: "ind-1".to_string(),
                    batch_id: Some("batch-salmon".to_string()),
                },
            },
            CulinaryGesture {
                gesture_id: "g04-sear-salmon".to_string(),
                trigger: GestureTrigger::AtTime { time_s: 185.0 },
                kind: CulinaryGestureKind::SetBurner {
                    fixture_id: "ind-1".to_string(),
                    power_fraction: 0.65,
                    target_surface_k: Some(483.15),
                },
            },
            CulinaryGesture {
                gesture_id: "g05-flip-salmon".to_string(),
                trigger: GestureTrigger::TemperatureThreshold {
                    target_id: "batch-salmon".to_string(),
                    threshold_k: 318.15,
                    rising: true,
                    timeout_s: 360.0,
                },
                kind: CulinaryGestureKind::Flip {
                    batch_id: "batch-salmon".to_string(),
                    vessel_id: "pan-salmon".to_string(),
                },
            },
        ],
    }
}

fn live_catalog_and_digests() -> (KitchenCardCatalog, String, String) {
    let ribeye = load_live_food_pack("beef-ribeye-steak");
    let salmon = load_live_food_pack("salmon-atlantic-fillet");
    let brisket = load_live_food_pack("beef-brisket-flat");
    let ribeye_hex = ribeye.content_hash().to_hex();
    let salmon_hex = salmon.content_hash().to_hex();

    let mut catalog = KitchenCardCatalog::default();
    catalog.insert(ribeye);
    catalog.insert(salmon);
    catalog.insert(brisket);
    (catalog, ribeye_hex, salmon_hex)
}

#[test]
fn compiles_valid_assembly_with_live_kitchen_v1_cards_and_intersects_validity() {
    let (catalog, ribeye_hex, salmon_hex) = live_catalog_and_digests();
    assert!(
        catalog.get_by_digest(&ribeye_hex).is_some(),
        "catalog must index packs by lowercase BLAKE3 hex digest"
    );
    assert!(
        catalog
            .get_by_id("kitchen-food-beef-ribeye-steak")
            .is_some(),
        "catalog must index packs by canonical pack_id"
    );

    let assembly = build_valid_assembly(&ribeye_hex, &salmon_hex);
    let bundle = compile_kitchen_assembly(&assembly, &catalog)
        .expect("valid assembly with live kitchen-v1 cards must compile cleanly");

    let expected_hash = assembly.content_hash().expect("canonical content hash");
    assert_eq!(bundle.assembly_hash, expected_hash);
    assert_eq!(bundle.epoch_plan.assembly_hash, expected_hash);
    assert_eq!(bundle.epoch_plan.epochs.len(), 5);
    assert_eq!(
        bundle.epoch_plan.epochs[0].transition_kind,
        EpochTransitionKind::ContinuousControl
    );
    assert_eq!(
        bundle.epoch_plan.epochs[4].transition_kind,
        EpochTransitionKind::BoundaryTopologyChange
    );
    assert!(bundle.epoch_plan.epochs[4].guard_trigger.is_some());
    assert!(
        bundle
            .epoch_plan
            .control_signals
            .contains_key("combi-1.setpoint_k")
    );
    assert!(
        bundle
            .epoch_plan
            .control_signals
            .contains_key("ind-1.power_fraction")
    );

    assert_eq!(bundle.resolved_pack_hashes.len(), 2);
    assert_eq!(
        bundle
            .resolved_pack_hashes
            .get("kitchen-food-beef-ribeye-steak")
            .expect("ribeye hash")
            .to_hex(),
        ribeye_hex
    );
    assert_eq!(
        bundle
            .resolved_pack_hashes
            .get("kitchen-food-salmon-atlantic-fillet")
            .expect("salmon hash")
            .to_hex(),
        salmon_hex
    );

    // Proximate card spans [233.15, 423.15] K while GAB sorption spans [273.15, 423.15] K,
    // so conservative intersection must tighten lower temperature bound to 273.15 K.
    assert!(!bundle.combined_validity.is_empty());
    assert_eq!(bundle.combined_validity.bound("T"), Some((273.15, 423.15)));
    assert_eq!(
        bundle.combined_validity.bound("P"),
        Some((50_000.0, 200_000.0))
    );
    assert_wire_oem_clean(&bundle.canonical_wire_json).expect("compiled wire JSON is OEM-clean");
}

#[test]
fn refuses_law_v_l16_oem_brand_leaks_across_identifiers() {
    let (catalog, ribeye_hex, salmon_hex) = live_catalog_and_digests();

    // 1. OEM brand in assembly_id caught during validation with explicit OEM_BRAND_LEAK diagnostic.
    let mut bad_assembly_id = build_valid_assembly(&ribeye_hex, &salmon_hex);
    bad_assembly_id.assembly_id = "vulcan-line-screen-v1".to_string();
    let diags = compile_kitchen_assembly(&bad_assembly_id, &catalog)
        .expect_err("Law V-L16 must refuse OEM brand in assembly_id");
    assert!(
        diags
            .iter()
            .any(|d| d.code == "OEM_BRAND_LEAK" && d.severity == DiagnosticSeverity::Error),
        "expected OEM_BRAND_LEAK diagnostic, got {diags:?}"
    );

    // 2. OEM brand buried in an inner identifier (batch_id) caught fail-closed by canonical JSON gate.
    let mut bad_batch_id = build_valid_assembly(&ribeye_hex, &salmon_hex);
    bad_batch_id.batches[0].batch_id = "batch-pitco-steak".to_string();
    bad_batch_id.gestures[1].kind = CulinaryGestureKind::LoadVessel {
        vessel_id: "pan-ribeye".to_string(),
        fixture_id: "combi-1".to_string(),
        batch_id: Some("batch-pitco-steak".to_string()),
    };
    let inner_diags = compile_kitchen_assembly(&bad_batch_id, &catalog)
        .expect_err("Law V-L16 must refuse OEM brand in nested batch_id");
    assert!(
        inner_diags
            .iter()
            .any(|d| d.code == "OEM_BRAND_LEAK" && d.severity == DiagnosticSeverity::Error),
        "expected OEM_BRAND_LEAK diagnostic for inner identifier, got {inner_diags:?}"
    );
}

#[test]
fn refuses_missing_card_digest_mismatch_and_out_of_validity_domain() {
    let (mut catalog, ribeye_hex, salmon_hex) = live_catalog_and_digests();

    // 1. Missing/typo food_pack_id -> UNKNOWN_FOOD_PACK with ranked closest-card Decalogue P10 suggestion.
    let mut missing_card = build_valid_assembly(&ribeye_hex, &salmon_hex);
    missing_card.batches[0].food_pack_id = "kitchen-food-beef-ribeye-stak".to_string();
    let missing_diags = compile_kitchen_assembly(&missing_card, &catalog)
        .expect_err("unregistered food pack must be refused");
    let unknown = missing_diags
        .iter()
        .find(|d| d.code == "UNKNOWN_FOOD_PACK")
        .expect("UNKNOWN_FOOD_PACK diagnostic");
    assert_eq!(unknown.field_path, "$.batches[0].food_pack_id");
    assert!(
        unknown
            .suggestions
            .first()
            .is_some_and(|s| s.contains("kitchen-food-beef-ribeye-steak")),
        "top Decalogue P10 suggestion should rank exact typo target first: {:?}",
        unknown.suggestions
    );

    // 2. Tampered BLAKE3 digest -> MATDB_DIGEST_MISMATCH pointing to actual catalog digest.
    let mut bad_digest = build_valid_assembly(&ribeye_hex, &salmon_hex);
    bad_digest.batches[0].matdb_card_digest = synthetic_hex_digest('f');
    let digest_diags = compile_kitchen_assembly(&bad_digest, &catalog)
        .expect_err("mismatched BLAKE3 card digest must be refused");
    let mismatch = digest_diags
        .iter()
        .find(|d| d.code == "MATDB_DIGEST_MISMATCH")
        .expect("MATDB_DIGEST_MISMATCH diagnostic");
    assert_eq!(mismatch.field_path, "$.batches[0].matdb_card_digest");
    assert!(
        mismatch.suggestions.iter().any(|s| s.contains(&ribeye_hex)),
        "digest mismatch suggestion should emit the verified catalog digest"
    );

    // 3. Batch initial_temp_k outside the live pack's T in [273.15, 423.15] K validity domain
    //    (still inside fs-scenario's coarse [200, 550] K syntactic range).
    let mut out_of_domain = build_valid_assembly(&ribeye_hex, &salmon_hex);
    out_of_domain.batches[0].initial_temp_k = 460.0;
    let ood_diags = compile_kitchen_assembly(&out_of_domain, &catalog)
        .expect_err("batch temperature outside matdb pack ValidityDomain must be refused");
    let ood = ood_diags
        .iter()
        .find(|d| d.code == "OUT_OF_VALIDITY_DOMAIN")
        .expect("OUT_OF_VALIDITY_DOMAIN diagnostic");
    assert_eq!(ood.field_path, "$.batches[0].initial_temp_k");

    // 4. Two co-compiled packs whose T validity intervals are disjoint ([273.15, 423.15] K vs
    //    [450.0, 520.0] K) must refuse with OUT_OF_VALIDITY_DOMAIN on the empty intersection.
    let high_temp_manifest = "frankensim.matdb-manifest.v1\n\
        pack_id\tkitchen-food-high-temp-sugar-caramel\n\
        redistribution\tpermitted\tSynthetic unit-test validity-intersection fixture\n\
        citation\tSynthetic high-temperature validity fixture\n\
        license\tCC0-1.0\n\
        source\tprimary\tconstitutive.tsv\tconstitutive-v1\n";
    let high_temp_source = "frankensim.constitutive-source.v1\n\
        model\tcaramel\tkitchen-sugar-caramel-test\t1\t0\tzero\tbounded\n\
        parameter\tcaramel\tactivation_e\t120000\tJ/mol\n\
        validity\tcaramel\tT\t450.0\t520.0\tK\n\
        validity\tcaramel\tP\t50000\t200000\tPa\n";
    let high_temp_pack = compile_constitutive_text(high_temp_manifest, high_temp_source)
        .expect("valid synthetic high-temp pack");
    let high_temp_hex = high_temp_pack.content_hash().to_hex();
    catalog.insert(high_temp_pack);

    let mut disjoint = build_valid_assembly(&ribeye_hex, &salmon_hex);
    disjoint.batches[1].food_pack_id = "kitchen-food-high-temp-sugar-caramel".to_string();
    disjoint.batches[1].matdb_card_digest = high_temp_hex;
    disjoint.batches[1].initial_temp_k = 470.0;
    let disjoint_diags = compile_kitchen_assembly(&disjoint, &catalog)
        .expect_err("disjoint pack ValidityDomain intersection must be refused");
    assert!(
        disjoint_diags
            .iter()
            .any(|d| d.code == "OUT_OF_VALIDITY_DOMAIN" && d.field_path == "$.batches"),
        "expected OUT_OF_VALIDITY_DOMAIN on $.batches for disjoint packs, got {disjoint_diags:?}"
    );
}

#[test]
fn canonical_wire_json_and_hash_are_byte_exact_deterministic() {
    let (catalog, ribeye_hex, salmon_hex) = live_catalog_and_digests();
    let assembly = build_valid_assembly(&ribeye_hex, &salmon_hex);

    let first = compile_kitchen_assembly(&assembly, &catalog).expect("first compilation");
    let second = compile_kitchen_assembly(&assembly, &catalog).expect("second compilation");
    assert_eq!(first.canonical_wire_json, second.canonical_wire_json);
    assert_eq!(first.assembly_hash, second.assembly_hash);
    assert_eq!(first.epoch_plan, second.epoch_plan);
    assert_eq!(first.resolved_pack_hashes, second.resolved_pack_hashes);
    assert_eq!(first.combined_validity, second.combined_validity);

    // Roundtrip canonical JSON back into KitchenAssembly and re-compile: bytes & digest stay identical.
    let reparsed = KitchenAssembly::from_canonical_json(&first.canonical_wire_json)
        .expect("canonical wire JSON roundtrip decode");
    let third = compile_kitchen_assembly(&reparsed, &catalog).expect("post-roundtrip compilation");
    assert_eq!(first.canonical_wire_json, third.canonical_wire_json);
    assert_eq!(first.assembly_hash, third.assembly_hash);
}
