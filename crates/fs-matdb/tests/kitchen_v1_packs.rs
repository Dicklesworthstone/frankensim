//! Integration & conformance tests for `data/matdb/kitchen-v1/` culinary,
//! cooking-oil, LPG-fuel, and commercial-refrigerant `fs-matdb` packs (KM0.3).
//!
//! Compiles every pack directly from its on-disk `manifest.tsv` and
//! `constitutive.tsv` / `species.tsv` through `fs-qty` linear/affine unit
//! parsing and `fs-matdb` `NormalizedModelPack` / `NormalizedSpeciesPack`
//! verification, enforcing:
//! - category pack count floors (`>= 60` foods, `8` oils, `2` LPG fuels, `5` refrigerants);
//! - deterministic BLAKE3 digest stability across repeated loads and byte verification;
//! - zero OEM / commercial brand names (Law V-L16);
//! - honest provenance tags, explicit SI dimensions, and bounded `ValidityDomain`;
//! - food proximate conservation, porous/van Genuchten, and KM0.1 GAB invariants;
//! - cooking-oil smoke-point ordering, safety-bound hierarchy, and aging kinetics;
//! - LPG `janaf-298.15K-formation` species & PR-EOS constants;
//! - refrigerant ASHRAE 34 classes, Peneloux shifts, R-744 transcritical `T_c`,
//!   and R-404A / R-448A zeotropic blend mole fractions;
//! - planted-negative out-of-`ValidityDomain` and malformed-pack refusals.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, MODEL_PACK_TARGET_BASIS,
    ModelNormalizationReceipt, ModelNormalizationTarget, NormalizedModelPack,
    NormalizedSpeciesPack, Provenance, SPECIES_MOLAR_MASS_DIMS, SPECIES_PACK_TARGET_BASIS,
    SPECIES_REFERENCE_PRESSURE_DIMS, SpeciesAssociation, SpeciesNormalizationReceipt,
    SpeciesNormalizationTarget, ValidityBoundSide,
};
use fs_qty::Dims;
use fs_qty::chemistry::SpeciesId;
use fs_qty::parse::{ParseBudget, parse_qty_with_budget};

const SOURCE_ENVELOPE_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-envelope.v1";
const SOURCE_FILE_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-file.v1";
const SOURCE_LITERAL_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-literal.v1";
const CONSTITUTIVE_COMPILER_ID: &str = "frankensim-matdb-constitutive-model-pack-compiler-v1";
const SPECIES_COMPILER_ID: &str = "frankensim-matdb-species-pack-compiler-v1";
const QTY_BUDGET: ParseBudget = ParseBudget::new(256, 32, 64, 256);

const DIMS_TEMP: Dims = Dims([0, 0, 0, 1, 0, 0]);
const DIMS_PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const DIMS_LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const DIMS_AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);
const DIMS_DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const DIMS_DENSITY_DT: Dims = Dims([-3, 1, 0, -1, 0, 0]);
const DIMS_SPECIFIC_HEAT: Dims = Dims([2, 0, -2, -1, 0, 0]);
const DIMS_SPECIFIC_HEAT_DT: Dims = Dims([2, 0, -2, -2, 0, 0]);
const DIMS_CONDUCTIVITY: Dims = Dims([1, 1, -3, -1, 0, 0]);
const DIMS_CONDUCTIVITY_DT: Dims = Dims([1, 1, -3, -2, 0, 0]);
const DIMS_VISCOSITY: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const DIMS_SURFACE_TENSION: Dims = Dims([0, 1, -2, 0, 0, 0]);
const DIMS_SURFACE_TENSION_DT: Dims = Dims([0, 1, -2, -1, 0, 0]);
const DIMS_MOLAR_ENERGY: Dims = Dims([2, 1, -2, 0, 0, -1]);
const DIMS_SPECIFIC_ENERGY: Dims = Dims([2, 0, -2, 0, 0, 0]);
const DIMS_MOLAR_VOLUME: Dims = Dims([3, 0, 0, 0, 0, -1]);
const DIMS_RATE: Dims = Dims([0, 0, -1, 0, 0, 0]);

/// Law V-L16 forbidden commercial OEM & consumer-brand tokens (case-insensitive word match).
const OEM_BRAND_DENYLIST: &[&str] = &[
    "vulcan",
    "garland",
    "pitco",
    "rational",
    "blodgett",
    "true",
    "hoshizaki",
    "manitowoc",
    "cambro",
    "alto-shaam",
    "hatco",
    "polyscience",
    "robot coupe",
    "hobart",
    "captiveaire",
    "turbochef",
    "merrychef",
    "star",
    "panasonic",
    "solstice",
    "opteon",
    "suva",
    "freon",
    "puron",
    "crisco",
    "wesson",
    "kerrygold",
    "barilla",
    "tyson",
    "perdue",
];

#[derive(Debug, Clone)]
struct ParsedManifest {
    pack_id: String,
    redistribution_terms: String,
    citation: String,
    license: String,
    source_file: String,
    profile: String,
}

#[derive(Debug, Clone)]
struct ParsedQty {
    value: f64,
    dims: Dims,
    scale: f64,
    offset: f64,
    unit: String,
    literal_hash: ContentHash,
}

#[derive(Debug, Clone)]
enum CompiledKitchenPack {
    Model(NormalizedModelPack),
    Species(NormalizedSpeciesPack),
}

impl CompiledKitchenPack {
    fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Model(pack) => pack.to_bytes(),
            Self::Species(pack) => pack.to_bytes(),
        }
    }

    fn content_hash(&self) -> ContentHash {
        match self {
            Self::Model(pack) => pack.content_hash(),
            Self::Species(pack) => pack.content_hash(),
        }
    }

    fn verify_roundtrip(&self) -> Result<(), String> {
        let bytes = self.to_bytes();
        let hash = self.content_hash();
        match self {
            Self::Model(_) => NormalizedModelPack::from_bytes_verified(hash, &bytes)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            Self::Species(_) => NormalizedSpeciesPack::from_bytes_verified(hash, &bytes)
                .map(|_| ())
                .map_err(|e| e.to_string()),
        }
    }

    fn as_model(&self) -> &NormalizedModelPack {
        match self {
            Self::Model(pack) => pack,
            Self::Species(pack) => panic!("expected model pack, got species {}", pack.pack_id()),
        }
    }

    fn as_species(&self) -> &NormalizedSpeciesPack {
        match self {
            Self::Species(pack) => pack,
            Self::Model(pack) => panic!("expected species pack, got model {}", pack.pack_id()),
        }
    }
}

fn kitchen_v1_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("matdb")
        .join("kitchen-v1")
}

fn list_pack_dirs(category: &str) -> Vec<PathBuf> {
    let dir = kitchen_v1_root().join(category);
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| path.is_dir())
        .collect();
    entries.sort();
    entries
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
    if value.to_bits() == (-0.0_f64).to_bits() {
        return Err(format!("forbidden negative zero token {raw:?}"));
    }
    Ok(value)
}

fn unit_transform(unit: &str) -> Result<(Dims, f64, f64), String> {
    if unit == "1" {
        return Ok((Dims::NONE, 1.0, 0.0));
    }
    if !unit
        .chars()
        .next()
        .is_some_and(|ch| ch.is_alphabetic() || ch == '%' || ch == 'µ')
    {
        return Err(format!("unit {unit:?} must start with a unit symbol"));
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
    let value = if unit == "1" {
        source_value
    } else {
        let parsed = parse_qty_with_budget(&format!("{number} {unit}"), QTY_BUDGET)
            .map_err(|e| format!("fs-qty refused {number:?} {unit:?}: {e}"))?;
        if parsed.dims != dims {
            return Err(format!("dimension mismatch parsing {number:?} {unit:?}"));
        }
        parsed.value
    };
    let receipt_value = source_value * scale + offset;
    let tol = f64::EPSILON * 8.0 * value.abs().max(receipt_value.abs()).max(1.0);
    if !receipt_value.is_finite() || (receipt_value - value).abs() > tol {
        return Err(format!(
            "non-reproducible unit transform on {number} {unit}"
        ));
    }
    let mut literal_payload = Vec::new();
    literal_payload.extend_from_slice(number.as_bytes());
    literal_payload.push(b'\t');
    literal_payload.extend_from_slice(unit.as_bytes());
    Ok(ParsedQty {
        value: positive_zero(receipt_value),
        dims,
        scale,
        offset,
        unit: unit.to_string(),
        literal_hash: hash_domain(SOURCE_LITERAL_DOMAIN, &literal_payload),
    })
}

fn parse_manifest(text: &str) -> Result<ParsedManifest, String> {
    if text.as_bytes().contains(&0) {
        return Err("NUL byte in manifest".to_string());
    }
    let mut lines = text.lines();
    if lines.next() != Some("frankensim.matdb-manifest.v1") {
        return Err("manifest must begin with frankensim.matdb-manifest.v1".to_string());
    }
    let (mut pack_id, mut terms, mut citation, mut license, mut source) =
        (None, None, None, None, None);
    for (idx, line) in lines.enumerate() {
        if line.is_empty() {
            return Err(format!("blank line at manifest:{}", idx + 2));
        }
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

fn parse_constitutive_source(text: &str) -> Result<ConstitutiveTables, String> {
    if text.as_bytes().contains(&0) {
        return Err("NUL byte in constitutive source".to_string());
    }
    let mut lines = text.lines();
    if lines.next() != Some("frankensim.constitutive-source.v1") {
        return Err("constitutive source must begin with frankensim.constitutive-source.v1".into());
    }
    let mut models = BTreeMap::new();
    let mut params = BTreeMap::new();
    let mut axes = BTreeMap::new();
    for (idx, line) in lines.enumerate() {
        let ln = idx + 2;
        if line.is_empty() {
            return Err(format!("blank line at constitutive:{ln}"));
        }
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
                if models
                    .insert(
                        f[1].to_string(),
                        ModelMeta {
                            law: f[2].to_string(),
                            law_version,
                            state_version,
                            initial,
                            bounded,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("duplicate model {} at line {ln}", f[1]));
                }
            }
            "parameter" if f.len() == 5 => {
                let qty = parse_quantity(f[3], f[4], true)?;
                if params
                    .insert((f[1].to_string(), f[2].to_string()), qty)
                    .is_some()
                {
                    return Err(format!(
                        "duplicate parameter {}.{} at line {ln}",
                        f[1], f[2]
                    ));
                }
            }
            "validity" if f.len() == 6 => {
                let lo = parse_quantity(f[3], f[5], false)?;
                let hi = parse_quantity(f[4], f[5], false)?;
                if lo.dims != hi.dims || lo.value > hi.value {
                    return Err(format!("invalid validity bounds at line {ln}"));
                }
                if axes
                    .insert((f[1].to_string(), f[2].to_string()), (lo, hi))
                    .is_some()
                {
                    return Err(format!("duplicate validity axis at line {ln}"));
                }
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

fn build_model_card_and_receipts(
    id: &str,
    meta: ModelMeta,
    manifest: &ParsedManifest,
    params: &BTreeMap<(String, String), ParsedQty>,
    axes: &BTreeMap<(String, String), (ParsedQty, ParsedQty)>,
    hashes: [ContentHash; 2],
) -> Result<(ConstitutiveModelCard, Vec<ModelNormalizationReceipt>), String> {
    let [artifact, source_hash] = hashes;
    let mut validity = ValidityDomain::unconstrained();
    let mut model_axes = Vec::new();
    for ((m, axis), (lo, hi)) in axes {
        if m == id {
            validity = validity.with(axis, lo.value, hi.value);
            model_axes.push((axis, lo, hi));
        }
    }
    if meta.bounded == model_axes.is_empty() {
        return Err(format!("model {id}: bounded/axes mismatch"));
    }
    let fields: BTreeMap<String, LawParameter> = params
        .iter()
        .filter(|((m, _), _)| m == id)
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
    let mut receipts = Vec::new();
    for ((m, name), qty) in params {
        if m == id {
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
    Ok((card, receipts))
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
    if models.is_empty() {
        return Err("at least one model is required".to_string());
    }
    for (id, _) in params.keys().chain(axes.keys()) {
        if !models.contains_key(id) {
            return Err(format!("parameter/axis references undeclared model {id}"));
        }
    }
    let source_hash = hash_domain(SOURCE_FILE_DOMAIN, source_text.as_bytes());
    let mut envelope = Vec::new();
    envelope.extend_from_slice(manifest_text.as_bytes());
    envelope.extend_from_slice(&source_hash.0);
    let artifact = hash_domain(SOURCE_ENVELOPE_DOMAIN, &envelope);
    let mut cards = Vec::new();
    let mut receipts = Vec::new();
    for (id, meta) in models {
        let (card, card_receipts) = build_model_card_and_receipts(
            &id,
            meta,
            &manifest,
            &params,
            &axes,
            [artifact, source_hash],
        )?;
        cards.push(card);
        receipts.extend(card_receipts);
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

fn compile_species_text(
    manifest_text: &str,
    source_text: &str,
) -> Result<NormalizedSpeciesPack, String> {
    let manifest = parse_manifest(manifest_text)?;
    if manifest.profile != "species-v1" {
        return Err(format!("expected species-v1, got {}", manifest.profile));
    }
    let mut lines = source_text.lines();
    if lines.next() != Some("frankensim.species-source.v1") {
        return Err("species source must begin with frankensim.species-source.v1".to_string());
    }
    let row = lines
        .next()
        .ok_or_else(|| "missing species record".to_string())?;
    if lines.next().is_some() {
        return Err("species-v1 admits exactly one species record".to_string());
    }
    let f: Vec<&str> = row.split('\t').collect();
    if f.len() != 9 || f[0] != "species" {
        return Err("malformed species-v1 row".to_string());
    }
    let species = SpeciesId::new(f[1]).map_err(|e| format!("bad SpeciesId: {e:?}"))?;
    let molar_mass = parse_quantity(f[2], f[3], true)?;
    let ref_pressure = parse_quantity(f[6], f[7], true)?;
    if molar_mass.dims != SPECIES_MOLAR_MASS_DIMS {
        return Err("species molar_mass dimension mismatch".to_string());
    }
    if ref_pressure.dims != SPECIES_REFERENCE_PRESSURE_DIMS {
        return Err("species reference_pressure dimension mismatch".to_string());
    }
    let source_hash = hash_domain(SOURCE_FILE_DOMAIN, source_text.as_bytes());
    let mut envelope = Vec::new();
    envelope.extend_from_slice(manifest_text.as_bytes());
    envelope.extend_from_slice(&source_hash.0);
    let artifact = hash_domain(SOURCE_ENVELOPE_DOMAIN, &envelope);
    let association = SpeciesAssociation::new(
        species,
        molar_mass.value,
        f[4],
        f[5],
        ref_pressure.value,
        f[8],
        vec![artifact, source_hash],
        Provenance {
            source: manifest.citation,
            license: manifest.license,
            artifact: Some(artifact),
        },
    )
    .map_err(|e| e.to_string())?;
    let receipts = vec![
        SpeciesNormalizationReceipt::new(
            SpeciesNormalizationTarget::MolarMass,
            molar_mass.literal_hash,
            molar_mass.dims,
            molar_mass.scale,
            molar_mass.offset,
            molar_mass.unit,
            SPECIES_PACK_TARGET_BASIS,
        ),
        SpeciesNormalizationReceipt::new(
            SpeciesNormalizationTarget::ReferencePressure,
            ref_pressure.literal_hash,
            ref_pressure.dims,
            ref_pressure.scale,
            ref_pressure.offset,
            ref_pressure.unit,
            SPECIES_PACK_TARGET_BASIS,
        ),
    ];
    NormalizedSpeciesPack::new(
        manifest.pack_id,
        SPECIES_COMPILER_ID,
        artifact,
        manifest.redistribution_terms,
        association,
        receipts,
    )
    .map_err(|e| e.to_string())
}

fn compile_pack_dir(dir: &Path) -> Result<(ParsedManifest, CompiledKitchenPack), String> {
    let manifest_text = fs::read_to_string(dir.join("manifest.tsv"))
        .map_err(|e| format!("read manifest in {}: {e}", dir.display()))?;
    let manifest = parse_manifest(&manifest_text)?;
    let source_text = fs::read_to_string(dir.join(&manifest.source_file))
        .map_err(|e| format!("read {} in {}: {e}", manifest.source_file, dir.display()))?;
    let pack = match manifest.profile.as_str() {
        "constitutive-v1" => {
            CompiledKitchenPack::Model(compile_constitutive_text(&manifest_text, &source_text)?)
        }
        "species-v1" => {
            CompiledKitchenPack::Species(compile_species_text(&manifest_text, &source_text)?)
        }
        other => return Err(format!("unexpected profile {other:?} in {}", dir.display())),
    };
    Ok((manifest, pack))
}

fn find_oem_token(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for &token in OEM_BRAND_DENYLIST {
        let mut start = 0;
        while let Some(offset) = lower[start..].find(token) {
            let pos = start + offset;
            let end = pos + token.len();
            let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
            let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return Some(token);
            }
            start = pos + 1;
        }
    }
    None
}

fn param_value(card: &ConstitutiveModelCard, name: &str, expected_dims: Dims) -> f64 {
    let p = card
        .parameters
        .get(name)
        .unwrap_or_else(|| panic!("missing parameter {name:?} on law {}", card.law.0));
    assert_eq!(
        p.dims, expected_dims,
        "dimension mismatch for {name:?} on law {}",
        card.law.0
    );
    assert!(p.value.is_finite(), "non-finite {name:?}");
    p.value
}

fn find_card<'a>(pack: &'a NormalizedModelPack, law: &str) -> &'a ConstitutiveModelCard {
    pack.models()
        .iter()
        .find(|card| card.law.0 == law)
        .unwrap_or_else(|| panic!("pack {} missing law {law:?}", pack.pack_id()))
}

#[test]
fn kitchen_v1_pack_counts_and_deterministic_blake3_digests() {
    let foods = list_pack_dirs("foods");
    let oils = list_pack_dirs("oils");
    let gases = list_pack_dirs("gases");
    let refrigerants = list_pack_dirs("refrigerants");

    assert!(
        foods.len() >= 60,
        "KM0.3 requires >= 60 food packs, found {}",
        foods.len()
    );
    assert_eq!(oils.len(), 8, "KM0.3 requires 8 cooking oil/fat packs");
    assert_eq!(
        gases.len(),
        4,
        "KM0.3 requires 2 LPG fuels x (species-v1 + constitutive-v1 PR-EOS) = 4 packs"
    );
    assert_eq!(
        refrigerants.len(),
        5,
        "KM0.3 requires 5 commercial refrigerant packs"
    );

    let mut seen_hashes = BTreeSet::new();
    for dir in foods.iter().chain(&oils).chain(&gases).chain(&refrigerants) {
        let (_, first) = compile_pack_dir(dir)
            .unwrap_or_else(|e| panic!("first compile failed for {}: {e}", dir.display()));
        let (_, second) = compile_pack_dir(dir)
            .unwrap_or_else(|e| panic!("second compile failed for {}: {e}", dir.display()));

        assert_eq!(
            first.to_bytes(),
            second.to_bytes(),
            "non-deterministic serialization for {}",
            dir.display()
        );
        assert_eq!(
            first.content_hash(),
            second.content_hash(),
            "non-deterministic BLAKE3 content hash for {}",
            dir.display()
        );
        first
            .verify_roundtrip()
            .unwrap_or_else(|e| panic!("verified roundtrip failed for {}: {e}", dir.display()));
        assert!(
            seen_hashes.insert(first.content_hash()),
            "duplicate pack digest at {}",
            dir.display()
        );
    }
}

#[test]
fn kitchen_v1_zero_oem_brand_names_and_honest_provenance() {
    let valid_tiers = [
        "[provenance:measured",
        "[provenance:derived",
        "[provenance:empirical",
        "[provenance:borrowed",
        "[provenance:hand-set",
        "[provenance:fitted",
    ];
    for category in ["foods", "oils", "gases", "refrigerants"] {
        for dir in list_pack_dirs(category) {
            let (manifest, compiled) = compile_pack_dir(&dir)
                .unwrap_or_else(|e| panic!("compile failed for {}: {e}", dir.display()));
            for fname in ["manifest.tsv", manifest.source_file.as_str()] {
                let text = fs::read_to_string(dir.join(fname)).expect("read pack file");
                if let Some(hit) = find_oem_token(&text) {
                    panic!(
                        "Law V-L16 violation: OEM/brand token {hit:?} in {}/{}",
                        dir.display(),
                        fname
                    );
                }
            }
            assert!(!manifest.license.trim().is_empty());
            assert!(!manifest.redistribution_terms.trim().is_empty());
            assert!(
                valid_tiers
                    .iter()
                    .any(|tag| manifest.citation.contains(tag)),
                "pack {} missing explicit provenance tier tag",
                dir.display()
            );
            if let CompiledKitchenPack::Model(pack) = compiled {
                for card in pack.models() {
                    assert!(
                        !card.validity.bounds().is_empty() && !card.validity.is_empty(),
                        "card {} in {} must declare non-empty ValidityDomain",
                        card.law.0,
                        pack.pack_id()
                    );
                }
            }
        }
    }
}

#[test]
fn kitchen_v1_food_proximate_porous_and_gab_invariants() {
    for dir in list_pack_dirs("foods") {
        let (manifest, compiled) = compile_pack_dir(&dir)
            .unwrap_or_else(|e| panic!("food compile failed for {}: {e}", dir.display()));
        assert!(
            manifest.citation.contains("borrowed") || manifest.citation.contains("empirical"),
            "food {} must honestly tag porous/capillary/GAB parameters as borrowed/empirical",
            dir.display()
        );
        let pack = compiled.as_model();
        let prox = find_card(pack, "kitchen-food-proximate-porous");
        let w = param_value(prox, "water", Dims::NONE);
        let p = param_value(prox, "protein", Dims::NONE);
        let f = param_value(prox, "fat", Dims::NONE);
        let c = param_value(prox, "carbohydrate", Dims::NONE);
        let fb = param_value(prox, "fiber", Dims::NONE);
        let a = param_value(prox, "ash", Dims::NONE);
        for frac in [w, p, f, c, fb, a] {
            assert!(
                (0.0..=1.0).contains(&frac),
                "bad fraction in {}",
                pack.pack_id()
            );
        }
        assert!(
            ((w + p + f + c + fb + a) - 1.0).abs() <= 1e-4,
            "proximate sum != 1 in {}",
            pack.pack_id()
        );
        let x_b = param_value(prox, "x_b", Dims::NONE);
        assert!(x_b >= 0.0 && x_b <= w + 1e-9);
        let tf = param_value(prox, "t_f_k", DIMS_TEMP);
        assert!(tf > 240.0 && tf <= 273.15);
        let phi = param_value(prox, "porosity_gas", Dims::NONE);
        assert!((0.0..1.0).contains(&phi));
        assert!(param_value(prox, "rho_ref_20c", DIMS_DENSITY) > 200.0);
        assert!(param_value(prox, "rho_solid", DIMS_DENSITY) > 800.0);
        assert!(param_value(prox, "permeability_k", DIMS_AREA) > 0.0);
        assert!((0.0..1.0).contains(&param_value(prox, "s_wr", Dims::NONE)));
        assert!(param_value(prox, "pc_entry", DIMS_PRESSURE) > 0.0);
        let vg_n = param_value(prox, "vg_n", Dims::NONE);
        let vg_m = param_value(prox, "vg_m", Dims::NONE);
        assert!(vg_n > 1.0 && ((1.0 - 1.0 / vg_n) - vg_m).abs() < 1e-4);
        assert!(param_value(prox, "tortuosity_factor", Dims::NONE) >= 1.0);
        assert!((0.0..=1.0).contains(&param_value(prox, "krischer_anisotropy", Dims::NONE)));

        let gab = find_card(pack, "gab-sorption-isotherm");
        assert!(param_value(gab, "x_m", Dims::NONE) > 0.0);
        assert!(param_value(gab, "c0", Dims::NONE) > 0.0);
        assert!(param_value(gab, "delta_h_c", DIMS_MOLAR_ENERGY) > 0.0);
        let k0 = param_value(gab, "k0", Dims::NONE);
        let dhk = param_value(gab, "delta_h_k", DIMS_MOLAR_ENERGY);
        assert!(
            k0 > 0.0 && k0 < 1.0 && dhk <= 0.0,
            "GAB K(T) < 1 guarantee violated in {}",
            pack.pack_id()
        );
        assert!(gab.validity.bound("T").is_some());
    }
}

#[test]
fn kitchen_v1_oil_smoke_point_ordering_safety_and_aging() {
    let mut smoke_points = BTreeMap::new();
    for dir in list_pack_dirs("oils") {
        let slug = dir
            .file_name()
            .expect("slug")
            .to_string_lossy()
            .into_owned();
        let (_, compiled) =
            compile_pack_dir(&dir).unwrap_or_else(|e| panic!("oil compile failed for {slug}: {e}"));
        let card = find_card(compiled.as_model(), "kitchen-cooking-oil");
        let lipid = param_value(card, "lipid_mass_fraction", Dims::NONE);
        let water = param_value(card, "water_mass_fraction", Dims::NONE);
        let ms = param_value(card, "milk_solids_mass_fraction", Dims::NONE);
        let salt = param_value(card, "salt_nacl_mass_fraction", Dims::NONE);
        assert!(((lipid + water + ms + salt) - 1.0).abs() <= 1e-5);
        if slug == "butter-salted" {
            assert!(
                (0.014..=0.021).contains(&salt),
                "salted butter NaCl out of range"
            );
        }
        assert!(param_value(card, "t_ref", DIMS_TEMP) > 273.15);
        assert!(param_value(card, "rho_ref", DIMS_DENSITY) > 850.0);
        assert!(param_value(card, "drho_dt", DIMS_DENSITY_DT) < 0.0);
        assert!(param_value(card, "cp_ref", DIMS_SPECIFIC_HEAT) > 1500.0);
        assert!(param_value(card, "dcp_dt", DIMS_SPECIFIC_HEAT_DT) > 0.0);
        assert!(param_value(card, "k_ref", DIMS_CONDUCTIVITY) > 0.1);
        assert!(param_value(card, "dk_dt", DIMS_CONDUCTIVITY_DT) < 0.0);
        assert!(param_value(card, "mu_0", DIMS_VISCOSITY) > 0.0);
        assert!(param_value(card, "e_visc", DIMS_MOLAR_ENERGY) > 10_000.0);
        assert!(param_value(card, "sigma_ref", DIMS_SURFACE_TENSION) > 0.02);
        assert!(param_value(card, "dsigma_dt", DIMS_SURFACE_TENSION_DT) < 0.0);
        let t_smoke = param_value(card, "t_smoke_fresh", DIMS_TEMP);
        let t_flash = param_value(card, "t_flash", DIMS_TEMP);
        let t_auto = param_value(card, "t_autoignition", DIMS_TEMP);
        assert!(t_smoke < t_flash && t_flash < t_auto);
        assert!((560.0..=610.0).contains(&t_flash));
        assert!((625.0..=680.0).contains(&t_auto));
        for k_name in ["k_hyd", "k_ox", "k_poly"] {
            assert!(param_value(card, k_name, DIMS_RATE) > 0.0);
        }
        for ea_name in ["ea_hyd", "ea_ox", "ea_poly"] {
            assert!(param_value(card, ea_name, DIMS_MOLAR_ENERGY) > 50_000.0);
        }
        assert!(param_value(card, "beta_ffa", DIMS_TEMP) < 0.0);
        assert!(param_value(card, "beta_tpm", DIMS_TEMP) < 0.0);
        assert!(param_value(card, "gamma_tpm", Dims::NONE) > 1.0);
        assert!(param_value(card, "ffa_fresh", Dims::NONE) > 0.0);
        assert!((param_value(card, "tpm_discard_limit", Dims::NONE) - 0.25).abs() <= 1e-6);
        smoke_points.insert(slug, t_smoke);
    }

    let ordered = [
        "oil-olive-extra-virgin",
        "butter-unsalted",
        "fat-pork-lard-tallow",
        "oil-canola-refined",
        "oil-soybean-refined",
        "oil-peanut-refined",
        "clarified-butter-ghee",
    ];
    for pair in ordered.windows(2) {
        let lo = smoke_points[pair[0]];
        let hi = smoke_points[pair[1]];
        assert!(
            lo < hi,
            "expected smoke point {} ({lo} K) < {} ({hi} K)",
            pair[0],
            pair[1]
        );
    }
    assert!((smoke_points["butter-unsalted"] - smoke_points["butter-salted"]).abs() <= 1e-6);
}

#[test]
fn kitchen_v1_lpg_gases_species_and_pr_eos() {
    for (dir_name, species_id, mm_si) in [
        ("lpg-propane-species", "C3H8", 0.044_095_6),
        ("lpg-n-butane-species", "C4H10", 0.058_122_2),
    ] {
        let (_, compiled) = compile_pack_dir(&kitchen_v1_root().join("gases").join(dir_name))
            .unwrap_or_else(|e| panic!("failed {dir_name}: {e}"));
        let sp = compiled.as_species();
        assert_eq!(sp.pack_id(), species_id);
        assert_eq!(sp.association().standard_state_phase(), "gas");
        assert_eq!(sp.association().reference_eos(), "ideal-gas");
        assert_eq!(
            sp.association().elemental_reference(),
            "janaf-298.15K-formation"
        );
        assert!((sp.association().molar_mass() - mm_si).abs() <= 1e-6);
        assert!((sp.association().reference_pressure() - 100_000.0).abs() <= 1e-6);
    }
    for dir_name in ["lpg-propane-pr-eos", "lpg-n-butane-pr-eos"] {
        let (_, compiled) = compile_pack_dir(&kitchen_v1_root().join("gases").join(dir_name))
            .unwrap_or_else(|e| panic!("failed {dir_name}: {e}"));
        let card = find_card(compiled.as_model(), "peng-robinson-pure");
        assert!(param_value(card, "critical_temperature", DIMS_TEMP) > 350.0);
        assert!(param_value(card, "critical_pressure", DIMS_PRESSURE) > 3.5e6);
        assert!(param_value(card, "acentric_factor", Dims::NONE) > 0.1);
        assert!(param_value(card, "molar_mass", SPECIES_MOLAR_MASS_DIMS) > 0.04);
        assert!(param_value(card, "peneloux_volume_shift", DIMS_MOLAR_VOLUME).abs() > 1e-8);
        assert!(param_value(card, "normal_boiling_point", DIMS_TEMP) > 220.0);
        let lhv = param_value(card, "lhv_mass", DIMS_SPECIFIC_ENERGY);
        let hhv = param_value(card, "hhv_mass", DIMS_SPECIFIC_ENERGY);
        assert!(lhv > 44e6 && hhv > lhv);
        assert!(param_value(card, "sigma_lj", DIMS_LENGTH) > 4e-10);
        assert!(param_value(card, "eps_over_kb", DIMS_TEMP) > 200.0);
    }
}

#[test]
fn kitchen_v1_refrigerants_eos_peneloux_blends_and_r744_transcritical() {
    let expected_refrigs = [
        ("r290-propane", 1usize, 3.0_f64),
        ("r134a-hfc", 1, 1.0),
        ("r744-co2", 1, 1.0),
        ("r404a-blend", 3, 1.0),
        ("r448a-blend", 5, 1.0),
    ];
    for (slug, n_comp, expected_flam) in expected_refrigs {
        let (_, compiled) = compile_pack_dir(&kitchen_v1_root().join("refrigerants").join(slug))
            .unwrap_or_else(|e| panic!("failed refrigerant {slug}: {e}"));
        let card = find_card(compiled.as_model(), "peng-robinson-refrigerant-v1");
        assert!((param_value(card, "component_count", Dims::NONE) - n_comp as f64).abs() <= 1e-9);
        assert!((param_value(card, "ashrae34_toxicity_class", Dims::NONE) - 1.0).abs() <= 1e-9);
        assert!(
            (param_value(card, "ashrae34_flammability_class", Dims::NONE) - expected_flam).abs()
                <= 1e-9
        );
        let (mut w_sum, mut z_sum) = (0.0, 0.0);
        for i in 0..n_comp {
            w_sum += param_value(card, &format!("comp_{i}_mass_fraction"), Dims::NONE);
            z_sum += param_value(card, &format!("comp_{i}_mole_fraction"), Dims::NONE);
            assert!(
                param_value(card, &format!("comp_{i}_critical_temperature"), DIMS_TEMP) > 300.0
            );
            assert!(param_value(card, &format!("comp_{i}_critical_pressure"), DIMS_PRESSURE) > 3e6);
            assert!(param_value(card, &format!("comp_{i}_acentric_factor"), Dims::NONE) > 0.1);
            assert!(
                param_value(
                    card,
                    &format!("comp_{i}_molar_mass"),
                    SPECIES_MOLAR_MASS_DIMS
                ) > 0.04
            );
            assert!(
                param_value(card, &format!("comp_{i}_peneloux_c"), DIMS_MOLAR_VOLUME).abs() > 1e-8
            );
        }
        assert!(
            (w_sum - 1.0).abs() <= 1e-5,
            "{slug} mass fraction sum={w_sum}"
        );
        assert!(
            (z_sum - 1.0).abs() <= 1e-5,
            "{slug} mole fraction sum={z_sum}"
        );
        if slug == "r744-co2" {
            let tc = param_value(card, "mixture_critical_temperature", DIMS_TEMP);
            assert!((tc - 304.1282).abs() <= 0.01, "R-744 T_c must be 30.98 C");
            assert!(param_value(card, "near_critical_density_error_band", Dims::NONE) >= 0.18);
            let (_, t_hi) = card.validity.bound("T").expect("R-744 T bound");
            let (_, p_hi) = card.validity.bound("P").expect("R-744 P bound");
            assert!(
                t_hi > 304.13 && p_hi > 7.38e6,
                "R-744 must span transcritical regime"
            );
        }
        if slug == "r448a-blend" {
            assert!(param_value(card, "temperature_glide_1bar", DIMS_TEMP) > 5.0);
        }
    }
}

#[test]
fn kitchen_v1_planted_negative_out_of_validity_domain_refusals() {
    let (_, oil_compiled) =
        compile_pack_dir(&kitchen_v1_root().join("oils").join("oil-canola-refined"))
            .expect("canola pack");
    let oil_card = find_card(oil_compiled.as_model(), "kitchen-cooking-oil");
    let oil_in = BTreeMap::from([
        ("T".to_string(), 453.15),
        ("P".to_string(), 101_325.0),
        ("tpm".to_string(), 0.10),
    ]);
    assert!(oil_card.validity.contains(&oil_in));
    let oil_above_flash = BTreeMap::from([
        ("T".to_string(), 620.0),
        ("P".to_string(), 101_325.0),
        ("tpm".to_string(), 0.10),
    ]);
    assert!(!oil_card.validity.contains(&oil_above_flash));
    let oil_missing_axis = BTreeMap::from([("T".to_string(), 453.15)]);
    assert!(!oil_card.validity.contains(&oil_missing_axis));

    let (_, food_compiled) =
        compile_pack_dir(&kitchen_v1_root().join("foods").join("beef-ribeye-steak"))
            .expect("beef pack");
    let prox_card = find_card(food_compiled.as_model(), "kitchen-food-proximate-porous");
    assert!(!prox_card.validity.contains(&BTreeMap::from([
        ("T".to_string(), 180.0),
        ("P".to_string(), 101_325.0),
    ])));
    let gab_card = find_card(food_compiled.as_model(), "gab-sorption-isotherm");
    assert!(
        !gab_card
            .validity
            .contains(&BTreeMap::from([("T".to_string(), 250.0)]))
    );

    let (_, r744_compiled) =
        compile_pack_dir(&kitchen_v1_root().join("refrigerants").join("r744-co2"))
            .expect("r744 pack");
    let r744_card = find_card(r744_compiled.as_model(), "peng-robinson-refrigerant-v1");
    assert!(!r744_card.validity.contains(&BTreeMap::from([
        ("T".to_string(), 200.0),
        ("P".to_string(), 1.0e6),
    ])));
}

#[test]
fn kitchen_v1_planted_negative_malformed_pack_and_oem_refusals() {
    let good_manifest = "\
frankensim.matdb-manifest.v1\n\
pack_id\tplanted-neg\n\
redistribution\tpermitted\tPublic test fixture\n\
citation\tSynthetic test [provenance:hand-set]\n\
license\tCC0-1.0\n\
source\tprimary\tconstitutive.tsv\tconstitutive-v1\n";

    let affine_param = "\
frankensim.constitutive-source.v1\n\
model\tm\ttest-law\t1\t0\tzero\tbounded\n\
parameter\tm\tt_ref\t25\tdegC\n\
validity\tm\tT\t273.15\t373.15\tK\n";
    assert!(compile_constitutive_text(good_manifest, affine_param).is_err());

    let inverted_validity = "\
frankensim.constitutive-source.v1\n\
model\tm\ttest-law\t1\t0\tzero\tbounded\n\
parameter\tm\tk\t1.0\t1\n\
validity\tm\tT\t400\t300\tK\n";
    assert!(compile_constitutive_text(good_manifest, inverted_validity).is_err());

    let bounded_without_axes = "\
frankensim.constitutive-source.v1\n\
model\tm\ttest-law\t1\t0\tzero\tbounded\n\
parameter\tm\tk\t1.0\t1\n";
    assert!(compile_constitutive_text(good_manifest, bounded_without_axes).is_err());

    let duplicate_param = "\
frankensim.constitutive-source.v1\n\
model\tm\ttest-law\t1\t0\tzero\tbounded\n\
parameter\tm\tk\t1.0\t1\n\
parameter\tm\tk\t2.0\t1\n\
validity\tm\tT\t273.15\t373.15\tK\n";
    assert!(compile_constitutive_text(good_manifest, duplicate_param).is_err());

    let bad_species_manifest = "\
frankensim.matdb-manifest.v1\n\
pack_id\twrong-pack-id\n\
redistribution\tpermitted\tPublic test fixture\n\
citation\tSynthetic [provenance:derived]\n\
license\tCC0-1.0\n\
source\tprimary\tspecies.tsv\tspecies-v1\n";
    let species_source = "\
frankensim.species-source.v1\n\
species\tC3H8\t44.0956\tg/mol\tgas\tideal-gas\t100\tkPa\tjanaf-298.15K-formation\n";
    assert!(compile_species_text(bad_species_manifest, species_source).is_err());

    assert_eq!(
        find_oem_token("Commercial Rational combi oven"),
        Some("rational")
    );
}
