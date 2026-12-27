//! Integration & conformance tests for `data/matdb/kitchen-v1/{kinetics,dielectrics,surfaces}/`
//! culinary reaction-kinetics, microwave-dielectric, and cookware/equipment-surface
//! `fs-matdb` packs (KM0.4).
//!
//! Compiles every pack directly from its on-disk `manifest.tsv` and
//! `constitutive.tsv` through `fs-qty` linear/affine unit parsing and
//! `fs-matdb` `NormalizedModelPack` verification, enforcing:
//! - category pack count floors (`>= 16` kinetics, `6` dielectrics, `>= 11` surfaces);
//! - deterministic BLAKE3 digest stability across consecutive loads and verified byte roundtrip;
//! - zero OEM / commercial brand names (Law V-L16);
//! - explicit bibliographic provenance tier tags, linear SI parameter dimensions,
//!   and non-empty bounded `ValidityDomain`;
//! - Maillard `f(a_w)` bell curve, caramelization/pyrolysis ordering, meat protein
//!   denaturation ordering, 2-stage egg albumen coagulation + yolk coagulation,
//!   starch gelatinization/retrogradation, pectin softening, Rosso yeast fermentation
//!   (exothermic `-50 kJ/mol CO2`, stoichiometry `2 CO2 + 2 EtOH`, 4 C cold retard),
//!   LAB cold retarding, USDA FSIS Appendix A Salmonella/Listeria `D/z` tables
//!   (`PreOperationalDesignScreen / NoRegulatoryCertification`, explicitly distinct
//!   from C. botulinum retort `F_0`), frying-oil degradation, and Gordon-Taylor `T_g`;
//! - dielectric complex permittivity at 2.45 GHz and 915 MHz with >1000x thaw loss
//!   contrast (`liquid-water` vs `ice-ih`) and high-water food vs cooking-oil contrast;
//! - cookware surface Rohsenow `C_sf`, contact angle, clean vs seasoned IR emissivity,
//!   dry vs oiled contact conductance reciprocity, PTFE hard `533.15 K` (`260 C`)
//!   decomposition safety ceiling, Atkins blade-food cutting mechanics, Gosney-Olama
//!   `C_d = 0.663` doorway infiltration, and Wave-1 lumped cooling coils covering
//!   Denver altitude (`80 kPa`) and Phoenix ambient (`320 K`);
//! - planted-negative out-of-`ValidityDomain`, malformed-pack, and OEM-brand refusals.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{LN_10, PI};
use std::fs;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, MODEL_PACK_TARGET_BASIS,
    ModelNormalizationReceipt, ModelNormalizationTarget, NormalizedModelPack, Provenance,
    ValidityBoundSide,
};
use fs_qty::Dims;
use fs_qty::parse::{ParseBudget, parse_qty_with_budget};

const SOURCE_ENVELOPE_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-envelope.v1";
const SOURCE_FILE_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-file.v1";
const SOURCE_LITERAL_DOMAIN: &str = "org.frankensim.fs-matdb.kitchen-v1.source-literal.v1";
const CONSTITUTIVE_COMPILER_ID: &str = "frankensim-matdb-constitutive-model-pack-compiler-v1";
const QTY_BUDGET: ParseBudget = ParseBudget::new(256, 32, 64, 256);

const EPSILON_0_F_PER_M: f64 = 8.854_187_812_8e-12;

const DIMS_TEMP: Dims = Dims([0, 0, 0, 1, 0, 0]);
const DIMS_INV_TEMP: Dims = Dims([0, 0, 0, -1, 0, 0]);
const DIMS_TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const DIMS_RATE: Dims = Dims([0, 0, -1, 0, 0, 0]);
const DIMS_LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const DIMS_VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
const DIMS_PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const DIMS_INV_PRESSURE: Dims = Dims([1, -1, 2, 0, 0, 0]);
const DIMS_MOLAR_ENERGY: Dims = Dims([2, 1, -2, 0, 0, -1]);
const DIMS_SPECIFIC_ENERGY: Dims = Dims([2, 0, -2, 0, 0, 0]);
const DIMS_SURFACE_ENERGY: Dims = Dims([0, 1, -2, 0, 0, 0]);
const DIMS_POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const DIMS_THERMAL_CONDUCTANCE: Dims = Dims([2, 1, -3, -1, 0, 0]);
const DIMS_HTC: Dims = Dims([0, 1, -3, -1, 0, 0]);
const DIMS_CONTACT_RESISTANCE: Dims = Dims([0, -1, 3, 1, 0, 0]);
const DIMS_CONDUCTIVITY_ELEC: Dims = Dims([-3, -1, 3, 0, 2, 0]);
const DIMS_CONDUCTIVITY_ELEC_DT: Dims = Dims([-3, -1, 3, -1, 2, 0]);
const DIMS_MOL_PER_KG: Dims = Dims([0, -1, 0, 0, 0, 1]);
const DIMS_MOL_PER_KG_S: Dims = Dims([0, -1, -1, 0, 0, 1]);

/// Law V-L16 forbidden commercial OEM, fluoropolymer, and consumer-brand tokens
/// (case-insensitive word-boundary match).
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
    "teflon",
    "dupont",
    "chemours",
    "calphalon",
    "all-clad",
    "lodge",
    "le creuset",
    "staub",
    "pyrex",
    "corning",
    "kitchenaid",
    "cuisinart",
    "vitamix",
    "thermoworks",
    "anova",
    "breville",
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
    if fields.is_empty() {
        return Err(format!("model {id}: no parameters declared"));
    }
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

fn compile_pack_dir(dir: &Path) -> Result<(ParsedManifest, NormalizedModelPack), String> {
    let manifest_text = fs::read_to_string(dir.join("manifest.tsv"))
        .map_err(|e| format!("read manifest in {}: {e}", dir.display()))?;
    let manifest = parse_manifest(&manifest_text)?;
    let source_text = fs::read_to_string(dir.join(&manifest.source_file))
        .map_err(|e| format!("read {} in {}: {e}", manifest.source_file, dir.display()))?;
    let pack = compile_constitutive_text(&manifest_text, &source_text)?;
    Ok((manifest, pack))
}

fn load_named_pack(category: &str, slug: &str) -> (ParsedManifest, NormalizedModelPack) {
    let dir = kitchen_v1_root().join(category).join(slug);
    compile_pack_dir(&dir).unwrap_or_else(|e| panic!("failed to compile {category}/{slug}: {e}"))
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

fn find_model<'a>(pack: &'a NormalizedModelPack, model_id: &str) -> &'a ConstitutiveModelCard {
    let suffix = format!("[model:{model_id}]");
    pack.models()
        .iter()
        .find(|card| card.provenance.source.ends_with(&suffix))
        .unwrap_or_else(|| panic!("pack {} missing model {model_id:?}", pack.pack_id()))
}

fn maillard_aw_factor(a_w: f64, aw_peak: f64, aw_sigma: f64) -> f64 {
    if a_w <= 0.0 || a_w >= 1.0 {
        return 0.0;
    }
    let z = (a_w - aw_peak) / aw_sigma;
    (4.0 * a_w * (1.0 - a_w)) * (-0.5 * z * z).exp()
}

fn rosso_cardinal_gamma(t_k: f64, t_min_k: f64, t_opt_k: f64, t_max_k: f64) -> f64 {
    if t_k <= t_min_k || t_k >= t_max_k {
        return 0.0;
    }
    let dt_min = t_k - t_min_k;
    let num = (t_k - t_max_k) * dt_min * dt_min;
    let den = (t_opt_k - t_min_k)
        * ((t_opt_k - t_min_k) * (t_k - t_opt_k)
            - (t_opt_k - t_max_k) * (t_opt_k + t_min_k - 2.0 * t_k));
    num / den
}

fn gordon_taylor_tg(w_w: f64, t_g_solid_k: f64, t_g_water_k: f64, k_gt: f64) -> f64 {
    let w_s = 1.0 - w_w;
    (w_s * t_g_solid_k + k_gt * w_w * t_g_water_k) / (w_s + k_gt * w_w)
}

fn pasteurization_dwell_s(card: &ConstitutiveModelCard, t_k: f64) -> f64 {
    let t_ref_k = param_value(card, "t_ref_k", DIMS_TEMP);
    let d_ref_s = param_value(card, "d_ref_s", DIMS_TIME);
    let z_k = param_value(card, "z_k", DIMS_TEMP);
    let target_log = param_value(card, "target_log_reduction", Dims::NONE);
    let exponent = ((t_ref_k - t_k) / z_k) * LN_10;
    target_log * d_ref_s * exponent.exp()
}

fn dielectric_total_loss_at_ref(card: &ConstitutiveModelCard) -> f64 {
    let freq_hz = param_value(card, "freq_hz", DIMS_RATE);
    let eps_dip = param_value(card, "eps_double_prime_dipolar_ref", Dims::NONE);
    let sigma = param_value(card, "sigma_ionic_ref", DIMS_CONDUCTIVITY_ELEC);
    eps_dip + sigma / (2.0 * PI * freq_hz * EPSILON_0_F_PER_M)
}

#[test]
fn kitchen_v1_km04_pack_counts_and_deterministic_blake3_digests() {
    let kinetics = list_pack_dirs("kinetics");
    let dielectrics = list_pack_dirs("dielectrics");
    let surfaces = list_pack_dirs("surfaces");

    assert!(
        kinetics.len() >= 16,
        "KM0.4 requires >= 16 culinary kinetic packs, found {}",
        kinetics.len()
    );
    assert_eq!(
        dielectrics.len(),
        6,
        "KM0.4 requires 6 microwave dielectric packs (water, ice Ih, beef, potato, butter, oil)"
    );
    assert!(
        surfaces.len() >= 11,
        "KM0.4 requires >= 11 surface/interface packs (7 cookware + cutting + doorway + 2 cooling coils), found {}",
        surfaces.len()
    );

    let mut seen_hashes = BTreeSet::new();
    let mut seen_pack_ids = BTreeSet::new();
    for dir in kinetics.iter().chain(&dielectrics).chain(&surfaces) {
        let (_, first) = compile_pack_dir(dir)
            .unwrap_or_else(|e| panic!("first compile failed for {}: {e}", dir.display()));
        let (_, second) = compile_pack_dir(dir)
            .unwrap_or_else(|e| panic!("second compile failed for {}: {e}", dir.display()));

        assert_eq!(
            first.to_bytes(),
            second.to_bytes(),
            "non-deterministic byte serialization for {}",
            dir.display()
        );
        assert_eq!(
            first.content_hash(),
            second.content_hash(),
            "non-deterministic BLAKE3 content hash for {}",
            dir.display()
        );
        NormalizedModelPack::from_bytes_verified(first.content_hash(), &first.to_bytes())
            .unwrap_or_else(|e| panic!("verified roundtrip failed for {}: {e}", dir.display()));
        assert!(
            seen_hashes.insert(first.content_hash()),
            "duplicate BLAKE3 pack digest at {}",
            dir.display()
        );
        assert!(
            seen_pack_ids.insert(first.pack_id().to_string()),
            "duplicate pack_id {} at {}",
            first.pack_id(),
            dir.display()
        );
    }
}

#[test]
fn kitchen_v1_km04_zero_oem_brand_names_and_honest_provenance() {
    let valid_tiers = [
        "[provenance:measured",
        "[provenance:derived",
        "[provenance:empirical",
        "[provenance:borrowed",
        "[provenance:hand-set",
        "[provenance:fitted",
    ];
    for category in ["kinetics", "dielectrics", "surfaces"] {
        for dir in list_pack_dirs(category) {
            let (manifest, pack) = compile_pack_dir(&dir)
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
            assert!(
                !manifest.license.trim().is_empty(),
                "empty license in {}",
                dir.display()
            );
            assert!(
                !manifest.redistribution_terms.trim().is_empty(),
                "empty redistribution terms in {}",
                dir.display()
            );
            assert!(
                valid_tiers
                    .iter()
                    .any(|tag| manifest.citation.contains(tag)),
                "pack {} missing explicit [provenance:...] tier tag",
                dir.display()
            );
            for card in pack.models() {
                assert!(
                    !card.validity.bounds().is_empty() && !card.validity.is_empty(),
                    "card {} in {} must declare non-empty bounded ValidityDomain",
                    card.law.0,
                    pack.pack_id()
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn kitchen_v1_kinetics_browning_protein_egg_starch_and_pectin_physics() {
    let (_, maillard_pack) = load_named_pack("kinetics", "maillard-browning");
    let maillard = find_model(&maillard_pack, "maillard");
    assert_eq!(maillard.law.0, "kitchen-maillard-arrhenius-aw");
    assert!(param_value(maillard, "pre_exponential_a", DIMS_RATE) > 1.0e10);
    assert!(param_value(maillard, "activation_energy_ea", DIMS_MOLAR_ENERGY) > 90_000.0);
    let aw_peak = param_value(maillard, "aw_peak", Dims::NONE);
    let aw_sigma = param_value(maillard, "aw_sigma", Dims::NONE);
    assert!((0.55..=0.80).contains(&aw_peak));
    assert!(aw_sigma > 0.05 && aw_sigma < 0.35);
    assert!(param_value(maillard, "delta_e_max", Dims::NONE) > 40.0);
    assert!(param_value(maillard, "delta_e_scale", Dims::NONE) > 0.0);
    let f_zero = maillard_aw_factor(0.0, aw_peak, aw_sigma);
    let f_low = maillard_aw_factor(0.30, aw_peak, aw_sigma);
    let f_peak = maillard_aw_factor(aw_peak, aw_peak, aw_sigma);
    let f_high = maillard_aw_factor(0.95, aw_peak, aw_sigma);
    let f_one = maillard_aw_factor(1.0, aw_peak, aw_sigma);
    assert!(f_zero.abs() <= 1e-12 && f_one.abs() <= 1e-12);
    assert!(
        f_peak > 5.0 * f_low && f_peak > 5.0 * f_high,
        "Maillard moisture-activity bell curve must peak strongly near a_w={aw_peak}"
    );
    let t_maillard = param_value(maillard, "t_onset_k", DIMS_TEMP);

    let (_, caramel_pack) = load_named_pack("kinetics", "caramelization-sucrose");
    let caramel = find_model(&caramel_pack, "caramelization");
    let t_caramel = param_value(caramel, "t_onset_k", DIMS_TEMP);
    assert!(param_value(caramel, "activation_energy_ea", DIMS_MOLAR_ENERGY) > 120_000.0);

    let (_, pyro_pack) = load_named_pack("kinetics", "surface-pyrolysis-charring");
    let pyro = find_model(&pyro_pack, "pyrolysis");
    let t_pyro = param_value(pyro, "t_onset_k", DIMS_TEMP);
    let char_f = param_value(pyro, "char_yield_fraction", Dims::NONE);
    let vol_f = param_value(pyro, "volatile_mass_fraction", Dims::NONE);
    assert!(((char_f + vol_f) - 1.0).abs() <= 1e-6);
    assert!(
        t_maillard < t_caramel && t_caramel < t_pyro,
        "onset ordering must satisfy Maillard ({t_maillard} K) < caramelization ({t_caramel} K) < pyrolysis ({t_pyro} K)"
    );
    assert!((t_caramel - 433.15).abs() <= 5.0);
    assert!(t_pyro >= 473.15);

    let (_, myosin_pack) = load_named_pack("kinetics", "meat-myosin-denaturation");
    let myosin = find_model(&myosin_pack, "myosin");
    let t_myosin = param_value(myosin, "t_onset_k", DIMS_TEMP);
    let p_myosin = param_value(myosin, "expulsion_pressure_scale", DIMS_PRESSURE);

    let (_, actin_pack) = load_named_pack("kinetics", "meat-actin-denaturation");
    let actin = find_model(&actin_pack, "actin");
    let t_actin = param_value(actin, "t_onset_k", DIMS_TEMP);
    let p_actin = param_value(actin, "expulsion_pressure_scale", DIMS_PRESSURE);
    assert!(
        (323.15..=328.15).contains(&t_myosin) && (341.15..=346.15).contains(&t_actin),
        "myosin (~50-55 C) and actin (~68-73 C) onset ranges"
    );
    assert!(t_myosin < t_actin && p_actin > p_myosin);

    let (_, collagen_pack) = load_named_pack("kinetics", "meat-collagen-gelatin-hydrolysis");
    let collagen = find_model(&collagen_pack, "collagen_hydrolysis");
    let t_collagen = param_value(collagen, "t_onset_k", DIMS_TEMP);
    assert!((333.15..=358.15).contains(&t_collagen));
    assert!(param_value(collagen, "min_water_activity", Dims::NONE) >= 0.7);
    assert!(param_value(collagen, "hydrolysis_enthalpy", DIMS_SPECIFIC_ENERGY) > 0.0);

    let (_, albumen_pack) = load_named_pack("kinetics", "egg-albumen-two-stage");
    let albumen = find_model(&albumen_pack, "albumen_two_stage");
    let t_ovo_trans = param_value(albumen, "stage1_t_onset_k", DIMS_TEMP);
    let t_ovalbumin = param_value(albumen, "stage2_t_onset_k", DIMS_TEMP);
    assert!((t_ovo_trans - 335.15).abs() <= 2.0, "ovotransferrin ~62 C");
    assert!((t_ovalbumin - 355.15).abs() <= 2.0, "ovalbumin ~82 C");
    assert!(t_ovo_trans < t_ovalbumin);
    assert!(param_value(albumen, "syneresis_expulsion_pa", DIMS_PRESSURE) > 10_000.0);

    let (_, yolk_pack) = load_named_pack("kinetics", "egg-yolk-coagulation");
    let yolk = find_model(&yolk_pack, "yolk_coagulation");
    let t_yolk_onset = param_value(yolk, "t_onset_k", DIMS_TEMP);
    let t_yolk_peak = param_value(yolk, "t_peak_k", DIMS_TEMP);
    assert!(t_ovo_trans < t_yolk_onset && t_yolk_peak < t_ovalbumin);

    let (_, starch_pack) = load_named_pack("kinetics", "starch-gelatinization-and-retrogradation");
    let gel = find_model(&starch_pack, "gelatinization");
    let t_gel_on = param_value(gel, "t_onset_excess_water_k", DIMS_TEMP);
    let t_gel_end = param_value(gel, "t_conclusion_excess_water_k", DIMS_TEMP);
    assert!((331.15..=334.15).contains(&t_gel_on));
    assert!((343.15..=347.15).contains(&t_gel_end));
    assert!(param_value(gel, "moisture_shift_coeff", DIMS_TEMP) > 50.0);
    let retro = find_model(&starch_pack, "retrogradation");
    assert!((param_value(retro, "t_peak_staling_k", DIMS_TEMP) - 277.15).abs() <= 1.0);
    assert!(param_value(retro, "t_melt_crystal_k", DIMS_TEMP) >= 330.0);
    assert!(param_value(retro, "avrami_k_at_4c", DIMS_RATE) > 0.0);

    let (_, pectin_pack) = load_named_pack("kinetics", "vegetable-pectin-softening");
    let pectin = find_model(&pectin_pack, "pectin_softening");
    let t_pec_on = param_value(pectin, "t_onset_k", DIMS_TEMP);
    let t_pec_rap = param_value(pectin, "t_rapid_k", DIMS_TEMP);
    assert!((355.15..=358.15).contains(&t_pec_on));
    assert!((360.15..=363.15).contains(&t_pec_rap));
    assert!(param_value(pectin, "activation_energy_ea", DIMS_MOLAR_ENERGY) > 90_000.0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn kitchen_v1_kinetics_fermentation_usda_lethality_oil_and_gordon_taylor() {
    let (_, yeast_pack) = load_named_pack("kinetics", "yeast-rosso-fermentation");
    let yeast = find_model(&yeast_pack, "s_cerevisiae");
    let t_min = param_value(yeast, "t_min_k", DIMS_TEMP);
    let t_opt = param_value(yeast, "t_opt_k", DIMS_TEMP);
    let t_max = param_value(yeast, "t_max_k", DIMS_TEMP);
    let t_div_halt = param_value(yeast, "t_division_halt_k", DIMS_TEMP);
    assert!(t_min < t_opt && t_opt < t_div_halt && t_div_halt < t_max);
    assert!((param_value(yeast, "delta_h_ferm_co2", DIMS_MOLAR_ENERGY) + 50_000.0).abs() <= 1.0);
    assert!((param_value(yeast, "stoich_co2_per_glucose", Dims::NONE) - 2.0).abs() <= 1e-9);
    assert!((param_value(yeast, "stoich_etoh_per_glucose", Dims::NONE) - 2.0).abs() <= 1e-9);
    assert!(param_value(yeast, "co2_rate_opt", DIMS_MOL_PER_KG_S) > 0.0);
    assert!(rosso_cardinal_gamma(t_min, t_min, t_opt, t_max).abs() <= 1e-12);
    assert!(rosso_cardinal_gamma(t_max, t_min, t_opt, t_max).abs() <= 1e-12);
    assert!((rosso_cardinal_gamma(t_opt, t_min, t_opt, t_max) - 1.0).abs() <= 1e-9);
    let gamma_4c = rosso_cardinal_gamma(277.15, t_min, t_opt, t_max);
    assert!(
        gamma_4c > 0.005 && gamma_4c < 0.10,
        "4 C cold retarding must remain strictly active yet slow, got gamma={gamma_4c}"
    );

    let (_, lab_pack) = load_named_pack("kinetics", "lab-cold-retarding");
    let lab = find_model(&lab_pack, "lactobacillus_sourdough");
    let cold_lo = param_value(lab, "cold_retard_low_k", DIMS_TEMP);
    let cold_hi = param_value(lab, "cold_retard_high_k", DIMS_TEMP);
    assert!((cold_lo - 275.15).abs() <= 0.5 && (cold_hi - 283.15).abs() <= 0.5);
    assert!(
        param_value(lab, "cold_lactic_to_acetic_ratio", Dims::NONE)
            < param_value(lab, "warm_lactic_to_acetic_ratio", Dims::NONE)
    );
    assert!(param_value(lab, "dough_buffer_capacity", DIMS_MOL_PER_KG) > 0.01);
    assert!(param_value(lab, "acid_rate_opt", DIMS_MOL_PER_KG_S) > 0.0);

    let (salm_manifest, salm_pack) = load_named_pack("kinetics", "usda-fsis-salmonella-lethality");
    assert!(
        salm_manifest
            .citation
            .contains("PreOperationalDesignScreen / NoRegulatoryCertification"),
        "USDA FSIS Salmonella pack must explicitly carry no-regulatory-certification disclaimer"
    );
    for model_id in [
        "beef_cooked",
        "poultry_5pct_fat",
        "pork_cooked",
        "liquid_whole_egg",
    ] {
        let card = find_model(&salm_pack, model_id);
        assert!(
            param_value(card, "is_c_botulinum_retort_f0", Dims::NONE).abs() <= 1e-12,
            "{model_id} must explicitly distinguish pasteurization P_(T_ref)^z from C. botulinum F_0"
        );
        assert!(param_value(card, "d_ref_s", DIMS_TIME) > 10.0);
        assert!(param_value(card, "z_k", DIMS_TEMP) > 3.0);
    }
    let beef_145f = pasteurization_dwell_s(find_model(&salm_pack, "beef_cooked"), 335.927_8);
    assert!(
        (180.0..=260.0).contains(&beef_145f),
        "USDA beef 6.5-log Salmonella dwell at 145 F should be ~3.8 min, got {beef_145f} s"
    );
    let poultry_165f =
        pasteurization_dwell_s(find_model(&salm_pack, "poultry_5pct_fat"), 347.038_9);
    assert!(
        poultry_165f < 15.0 && poultry_165f > 1.0,
        "USDA poultry 7.0-log Salmonella dwell at 165 F should be near-instant (<15 s), got {poultry_165f} s"
    );

    let (list_manifest, list_pack) = load_named_pack("kinetics", "usda-fsis-listeria-lethality");
    assert!(
        list_manifest
            .citation
            .contains("PreOperationalDesignScreen / NoRegulatoryCertification")
    );
    for model_id in ["ready_to_eat_meat", "poultry_deli"] {
        let card = find_model(&list_pack, model_id);
        assert!(param_value(card, "is_c_botulinum_retort_f0", Dims::NONE).abs() <= 1e-12);
        let dwell_70c = pasteurization_dwell_s(card, 343.15);
        assert!((80.0..=140.0).contains(&dwell_70c));
    }

    let (_, oil_deg_pack) = load_named_pack("kinetics", "frying-oil-degradation-kinetics");
    for model_id in ["refined_seed_oil", "animal_tallow_lard"] {
        let card = find_model(&oil_deg_pack, model_id);
        for rate_key in ["k_hyd_a", "k_ox_a", "k_poly_a"] {
            assert!(param_value(card, rate_key, DIMS_RATE) > 0.0);
        }
        for ea_key in ["ea_hyd", "ea_ox", "ea_poly"] {
            assert!(param_value(card, ea_key, DIMS_MOLAR_ENERGY) > 60_000.0);
        }
        assert!(param_value(card, "beta_smoke_ffa", DIMS_TEMP) > 1000.0);
        assert!(param_value(card, "beta_smoke_tpm", DIMS_TEMP) > 50.0);
        assert!(param_value(card, "gamma_visc_tpm", Dims::NONE) > 2.0);
        assert!((param_value(card, "tpm_discard_limit", Dims::NONE) - 0.25).abs() <= 1e-9);
    }

    let (_, gt_pack) = load_named_pack("kinetics", "crust-glass-transition-gordon-taylor");
    for model_id in ["fried_potato_crust", "bread_crust", "pastry_taco_shell"] {
        let card = find_model(&gt_pack, model_id);
        let t_g_s = param_value(card, "t_g_solid_k", DIMS_TEMP);
        let t_g_w = param_value(card, "t_g_water_k", DIMS_TEMP);
        let k_gt = param_value(card, "k_gt", Dims::NONE);
        let tg_dry = gordon_taylor_tg(0.0, t_g_s, t_g_w, k_gt);
        let tg_crisp = gordon_taylor_tg(0.05, t_g_s, t_g_w, k_gt);
        let tg_soggy = gordon_taylor_tg(0.15, t_g_s, t_g_w, k_gt);
        let tg_wet = gordon_taylor_tg(0.30, t_g_s, t_g_w, k_gt);
        assert!(tg_dry > tg_crisp && tg_crisp > tg_soggy && tg_soggy > tg_wet);
        assert!(tg_crisp > 330.0 && tg_soggy < 310.0);
    }
}

#[test]
fn kitchen_v1_dielectrics_dual_frequency_and_ice_to_water_thaw_runaway() {
    let mut loss_2450 = BTreeMap::new();
    let mut loss_915 = BTreeMap::new();

    for slug in [
        "liquid-water",
        "ice-ih",
        "lean-beef",
        "russet-potato",
        "unsalted-butter",
        "cooking-oil",
    ] {
        let (_, pack) = load_named_pack("dielectrics", slug);
        let c2450 = find_model(&pack, "freq_2450mhz");
        let c915 = find_model(&pack, "freq_915mhz");

        assert!((param_value(c2450, "freq_hz", DIMS_RATE) - 2.45e9).abs() <= 1.0);
        assert!((param_value(c915, "freq_hz", DIMS_RATE) - 9.15e8).abs() <= 1.0);

        for card in [c2450, c915] {
            assert_eq!(card.law.0, "kitchen-debye-ohmic-dielectric-v1");
            assert!(param_value(card, "t_ref_k", DIMS_TEMP) > 230.0);
            assert!(param_value(card, "eps_prime_ref", Dims::NONE) > 1.0);
            let _ = param_value(card, "deps_prime_dt", DIMS_INV_TEMP);
            assert!(param_value(card, "eps_double_prime_dipolar_ref", Dims::NONE) > 0.0);
            let _ = param_value(card, "deps_double_prime_dt", DIMS_INV_TEMP);
            assert!(param_value(card, "sigma_ionic_ref", DIMS_CONDUCTIVITY_ELEC) > 0.0);
            let _ = param_value(card, "dsigma_dt", DIMS_CONDUCTIVITY_ELEC_DT);
            assert!(param_value(card, "dsigma_dsalt", DIMS_CONDUCTIVITY_ELEC) > 0.0);
            assert!(param_value(card, "moisture_coupling_eps_prime", Dims::NONE) > 0.0);
            assert!(param_value(card, "moisture_coupling_eps_loss", Dims::NONE) > 0.0);
        }

        loss_2450.insert(slug, dielectric_total_loss_at_ref(c2450));
        loss_915.insert(slug, dielectric_total_loss_at_ref(c915));
    }

    let thaw_ratio_2450 = loss_2450["liquid-water"] / loss_2450["ice-ih"];
    let thaw_ratio_915 = loss_915["liquid-water"] / loss_915["ice-ih"];
    assert!(
        thaw_ratio_2450 > 1_000.0,
        "2.45 GHz liquid-water / ice-ih dielectric loss jump must exceed 1000x (got {thaw_ratio_2450:.1}x)"
    );
    assert!(
        thaw_ratio_915 > 1_000.0,
        "915 MHz liquid-water / ice-ih dielectric loss jump must exceed 1000x (got {thaw_ratio_915:.1}x)"
    );
    assert!(loss_2450["lean-beef"] > 50.0 * loss_2450["cooking-oil"]);
    assert!(loss_2450["russet-potato"] > 50.0 * loss_2450["cooking-oil"]);
    assert!(loss_2450["unsalted-butter"] > loss_2450["cooking-oil"]);
}

#[test]
#[allow(clippy::too_many_lines)]
fn kitchen_v1_surfaces_cookware_ptfe_ceiling_cutting_doorway_and_coils() {
    let cookware_slugs = [
        "cookware-ss304",
        "cookware-carbon-steel",
        "cookware-cast-iron-bare",
        "cookware-cast-iron-seasoned",
        "cookware-copper",
        "cookware-aluminum-anodized",
        "cookware-ptfe-nonstick",
    ];
    let mut adhesion = BTreeMap::new();
    let mut clean_eps = BTreeMap::new();
    let mut seasoned_eps = BTreeMap::new();

    for slug in cookware_slugs {
        let (_, pack) = load_named_pack("surfaces", slug);
        let card = find_model(&pack, "surface");
        assert_eq!(card.law.0, "kitchen-cookware-surface-v1");
        assert!(param_value(card, "rohsenow_csf_water", Dims::NONE) > 0.002);
        assert!((param_value(card, "rohsenow_n_water", Dims::NONE) - 1.0).abs() <= 1e-9);
        assert!(param_value(card, "rohsenow_csf_ethanol", Dims::NONE) > 0.001);
        assert!((param_value(card, "rohsenow_n_ethanol", Dims::NONE) - 1.7).abs() <= 1e-9);
        let theta_rad = param_value(card, "contact_angle_water", Dims::NONE);
        assert!(theta_rad > 0.5 && theta_rad < PI);
        let eps_c = param_value(card, "emissivity_clean", Dims::NONE);
        let eps_s = param_value(card, "emissivity_seasoned_oxidized", Dims::NONE);
        assert!(eps_c > 0.0 && eps_c <= eps_s && eps_s < 1.0);
        let h_dry = param_value(card, "contact_conductance_dry", DIMS_HTC);
        let h_oil = param_value(card, "contact_conductance_oiled", DIMS_HTC);
        let r_dry = param_value(card, "contact_resistance_dry", DIMS_CONTACT_RESISTANCE);
        let r_oil = param_value(card, "contact_resistance_oiled", DIMS_CONTACT_RESISTANCE);
        assert!((h_dry * r_dry - 1.0).abs() <= 1e-4);
        assert!((h_oil * r_oil - 1.0).abs() <= 1e-4);
        assert!(h_oil >= 3.0 * h_dry);
        let adh = param_value(card, "protein_adhesion_release_energy", DIMS_SURFACE_ENERGY);
        assert!(adh > 0.0);
        assert!(param_value(card, "surface_roughness_ra", DIMS_LENGTH) > 0.0);
        let t_max = param_value(card, "max_safe_temp_k", DIMS_TEMP);
        let (_, t_bound_hi) = card.validity.bound("T").expect("T bound");
        assert!(
            (t_max - t_bound_hi).abs() <= 1e-6,
            "{slug} max_safe_temp_k must match upper T ValidityDomain bound"
        );
        adhesion.insert(slug, adh);
        clean_eps.insert(slug, eps_c);
        seasoned_eps.insert(slug, eps_s);
    }

    assert!(
        seasoned_eps["cookware-cast-iron-seasoned"] / clean_eps["cookware-ss304"] > 4.0,
        "seasoned cast iron IR emissivity must exceed bare 304 SS by >4x"
    );
    assert!(
        adhesion["cookware-ptfe-nonstick"] < adhesion["cookware-cast-iron-seasoned"]
            && adhesion["cookware-cast-iron-seasoned"] < adhesion["cookware-ss304"]
    );

    let (_, ptfe_pack) = load_named_pack("surfaces", "cookware-ptfe-nonstick");
    let ptfe = find_model(&ptfe_pack, "surface");
    assert!((param_value(ptfe, "max_safe_temp_k", DIMS_TEMP) - 533.15).abs() <= 1e-9);
    assert!(
        param_value(ptfe, "contact_angle_water", Dims::NONE) > 1.85,
        "PTFE must be strongly hydrophobic (~110 deg)"
    );
    assert!(ptfe.validity.contains(&BTreeMap::from([
        ("T".to_string(), 533.15),
        ("P_contact".to_string(), 1_000.0),
    ])));
    assert!(!ptfe.validity.contains(&BTreeMap::from([
        ("T".to_string(), 533.16),
        ("P_contact".to_string(), 1_000.0),
    ])));

    let (_, cut_pack) = load_named_pack("surfaces", "atkins-blade-food-cutting");
    let mut gc_map = BTreeMap::new();
    for food in [
        "cheddar_cheese",
        "raw_beef",
        "cooked_beef",
        "raw_potato",
        "raw_onion",
        "raw_carrot",
        "crusty_bread",
    ] {
        let card = find_model(&cut_pack, food);
        let gc = param_value(card, "fracture_toughness_gc", DIMS_SURFACE_ENERGY);
        assert!(gc > 0.0);
        assert!(param_value(card, "shear_yield_k", DIMS_PRESSURE) > 0.0);
        assert!(param_value(card, "youngs_modulus_e", DIMS_PRESSURE) > 0.0);
        assert!(param_value(card, "flank_friction_mu", Dims::NONE) > 0.0);
        assert!(param_value(card, "archard_wear_coeff", DIMS_INV_PRESSURE) > 0.0);
        assert!(param_value(card, "edge_radius_ref_m", DIMS_LENGTH) > 0.0);
        gc_map.insert(food, gc);
    }
    assert!(
        gc_map["raw_beef"] > gc_map["cooked_beef"] && gc_map["cooked_beef"] > gc_map["raw_carrot"]
    );
    assert!(
        gc_map["raw_carrot"] > gc_map["raw_potato"]
            && gc_map["raw_potato"] > gc_map["cheddar_cheese"]
    );

    let (_, door_pack) = load_named_pack("surfaces", "doorway-gosney-olama-infiltration");
    for model_id in [
        "open_door_bare",
        "vinyl_strip_curtain",
        "air_curtain_medium",
    ] {
        let card = find_model(&door_pack, model_id);
        assert!(
            (param_value(card, "discharge_coeff_cd", Dims::NONE) - 0.663).abs() <= 1e-9,
            "Gosney-Olama C_d must be exact 0.663 (not generic 0.61 orifice coefficient)"
        );
        assert!(param_value(card, "doorway_flow_factor_df", Dims::NONE) > 0.0);
        assert!(param_value(card, "traffic_opening_factor_dt", Dims::NONE) > 0.0);
        assert!(param_value(card, "air_curtain_jet_velocity", DIMS_VELOCITY) >= 0.0);
    }
    assert!(
        param_value(
            find_model(&door_pack, "vinyl_strip_curtain"),
            "effectiveness_reduction",
            Dims::NONE
        ) > param_value(
            find_model(&door_pack, "air_curtain_medium"),
            "effectiveness_reduction",
            Dims::NONE
        )
    );
    assert!(
        param_value(
            find_model(&door_pack, "air_curtain_medium"),
            "air_curtain_jet_velocity",
            DIMS_VELOCITY
        ) > 5.0
    );

    for (slug, models) in [
        (
            "lumped-cooling-coil-walkin",
            ["walkin_cooler_18k_btuh", "walkin_freezer_24k_btuh"],
        ),
        (
            "lumped-cooling-coil-blast-chiller",
            ["blast_chiller_5pan", "blast_chiller_20pan"],
        ),
    ] {
        let (_, pack) = load_named_pack("surfaces", slug);
        for model_id in models {
            let card = find_model(&pack, model_id);
            assert!(param_value(card, "q_nom_w", DIMS_POWER) > 1_000.0);
            assert!(param_value(card, "ua_evap", DIMS_THERMAL_CONDUCTANCE) > 100.0);
            assert!(param_value(card, "ua_cond", DIMS_THERMAL_CONDUCTANCE) > 100.0);
            assert!(param_value(card, "cop_nom", Dims::NONE) > 1.0);
            assert!(param_value(card, "p_atm_nom_pa", DIMS_PRESSURE) > 95_000.0);
            assert!(param_value(card, "amb_derate_per_k", DIMS_INV_TEMP) < 0.0);
            assert!(param_value(card, "defrost_power_w", DIMS_POWER) >= 0.0);
            let t_box_nom = param_value(card, "t_box_nom_k", DIMS_TEMP);
            assert!(
                card.validity.contains(&BTreeMap::from([
                    ("T_box".to_string(), t_box_nom),
                    ("T_amb".to_string(), 320.0),
                    ("P_atm".to_string(), 80_000.0),
                ])),
                "{slug}/{model_id} must cover Denver high-altitude (80 kPa) and Phoenix hot ambient (320 K)"
            );
        }
    }
}

#[test]
fn kitchen_v1_km04_planted_negative_out_of_validity_domain_refusals() {
    let (_, ptfe_pack) = load_named_pack("surfaces", "cookware-ptfe-nonstick");
    let ptfe = find_model(&ptfe_pack, "surface");
    assert!(
        !ptfe.validity.contains(&BTreeMap::from([
            ("T".to_string(), 550.0),
            ("P_contact".to_string(), 500.0),
        ])),
        "PTFE must refuse temperatures above 533.15 K (260 C)"
    );
    assert!(
        !ptfe
            .validity
            .contains(&BTreeMap::from([("T".to_string(), 450.0)])),
        "missing P_contact axis must be refused"
    );

    let (_, maillard_pack) = load_named_pack("kinetics", "maillard-browning");
    let maillard = find_model(&maillard_pack, "maillard");
    assert!(!maillard.validity.contains(&BTreeMap::from([
        ("T".to_string(), 280.0),
        ("a_w".to_string(), 0.70),
        ("pH".to_string(), 6.5),
    ])));

    let (_, ice_pack) = load_named_pack("dielectrics", "ice-ih");
    let ice_2450 = find_model(&ice_pack, "freq_2450mhz");
    assert!(
        !ice_2450.validity.contains(&BTreeMap::from([
            ("T".to_string(), 290.0),
            ("X_w".to_string(), 1.0),
            ("X_salt".to_string(), 0.0),
        ])),
        "ice-ih dielectric card must refuse thawed liquid temperatures (>273.15 K)"
    );

    let (_, coil_pack) = load_named_pack("surfaces", "lumped-cooling-coil-walkin");
    let cooler = find_model(&coil_pack, "walkin_cooler_18k_btuh");
    assert!(!cooler.validity.contains(&BTreeMap::from([
        ("T_box".to_string(), 274.82),
        ("T_amb".to_string(), 340.0),
        ("P_atm".to_string(), 101_325.0),
    ])));
    assert!(!cooler.validity.contains(&BTreeMap::from([
        ("T_box".to_string(), 274.82),
        ("T_amb".to_string(), 308.15),
        ("P_atm".to_string(), 50_000.0),
    ])));
}

#[test]
fn kitchen_v1_km04_planted_negative_malformed_pack_and_oem_refusals() {
    let good_manifest = "\
frankensim.matdb-manifest.v1\n\
pack_id\tplanted-neg-km04\n\
redistribution\tpermitted\tPublic test fixture\n\
citation\tSynthetic test [provenance:hand-set]\n\
license\tCC0-1.0\n\
source\tprimary\tconstitutive.tsv\tconstitutive-v1\n";

    let affine_param = "\
frankensim.constitutive-source.v1\n\
model\tm\tkitchen-cookware-surface-v1\t1\t0\tzero\tbounded\n\
parameter\tm\tmax_safe_temp_k\t260\tdegC\n\
validity\tm\tT\t253.15\t533.15\tK\n";
    assert!(compile_constitutive_text(good_manifest, affine_param).is_err());

    let inverted_validity = "\
frankensim.constitutive-source.v1\n\
model\tm\tkitchen-cookware-surface-v1\t1\t0\tzero\tbounded\n\
parameter\tm\temissivity_clean\t0.85\t1\n\
validity\tm\tT\t533.15\t253.15\tK\n";
    assert!(compile_constitutive_text(good_manifest, inverted_validity).is_err());

    let bounded_without_axes = "\
frankensim.constitutive-source.v1\n\
model\tm\tkitchen-cookware-surface-v1\t1\t0\tzero\tbounded\n\
parameter\tm\temissivity_clean\t0.85\t1\n";
    assert!(compile_constitutive_text(good_manifest, bounded_without_axes).is_err());

    let duplicate_param = "\
frankensim.constitutive-source.v1\n\
model\tm\tkitchen-cookware-surface-v1\t1\t0\tzero\tbounded\n\
parameter\tm\temissivity_clean\t0.85\t1\n\
parameter\tm\temissivity_clean\t0.90\t1\n\
validity\tm\tT\t253.15\t533.15\tK\n";
    assert!(compile_constitutive_text(good_manifest, duplicate_param).is_err());

    let negative_zero = "\
frankensim.constitutive-source.v1\n\
model\tm\tkitchen-cookware-surface-v1\t1\t0\tzero\tbounded\n\
parameter\tm\tdefrost_power_w\t-0.0\tW\n\
validity\tm\tT\t253.15\t533.15\tK\n";
    assert!(compile_constitutive_text(good_manifest, negative_zero).is_err());

    assert_eq!(find_oem_token("Nonstick Teflon skillet"), Some("teflon"));
    assert_eq!(
        find_oem_token("Commercial True walk-in cooler"),
        Some("true")
    );
    assert_eq!(find_oem_token("Heavy Lodge cast iron"), Some("lodge"));
}

#[test]
fn kitchen_v1_sixteen_cookware_surfaces_expanded_coverage_and_ceilings() {
    let all_cookware_slugs = [
        "cookware-ss304",
        "cookware-ss304-ground-polished",
        "cookware-ss316-etched",
        "cookware-carbon-steel",
        "cookware-cast-iron-bare",
        "cookware-cast-iron-seasoned",
        "cookware-copper",
        "cookware-tin-lined-copper",
        "cookware-brass",
        "cookware-aluminum-anodized",
        "cookware-aluminum-bare",
        "cookware-chrome-griddle",
        "cookware-enamel-porcelain",
        "cookware-borosilicate-glass",
        "cookware-cordierite-hearth",
        "cookware-ptfe-nonstick",
    ];
    assert!(
        all_cookware_slugs.len() >= 15,
        "KDT/29.40 requires at least 15 cookware surface cards"
    );

    let mut clean_eps = BTreeMap::new();
    let mut csf_water = BTreeMap::new();
    for slug in all_cookware_slugs {
        let (_, pack) = load_named_pack("surfaces", slug);
        let card = find_model(&pack, "surface");
        assert_eq!(card.law.0, "kitchen-cookware-surface-v1");
        let csf = param_value(card, "rohsenow_csf_water", Dims::NONE);
        assert!(csf > 0.002 && csf < 0.03, "{slug} csf_water={csf}");
        assert!((param_value(card, "rohsenow_n_water", Dims::NONE) - 1.0).abs() <= 1e-9);
        assert!(param_value(card, "rohsenow_csf_ethanol", Dims::NONE) > 0.001);
        assert!((param_value(card, "rohsenow_n_ethanol", Dims::NONE) - 1.7).abs() <= 1e-9);
        let theta_rad = param_value(card, "contact_angle_water", Dims::NONE);
        assert!(theta_rad > 0.5 && theta_rad < PI, "{slug} theta_rad={theta_rad}");
        let eps_c = param_value(card, "emissivity_clean", Dims::NONE);
        let eps_s = param_value(card, "emissivity_seasoned_oxidized", Dims::NONE);
        assert!(eps_c > 0.0 && eps_c <= eps_s && eps_s < 1.0, "{slug}");
        let h_dry = param_value(card, "contact_conductance_dry", DIMS_HTC);
        let h_oil = param_value(card, "contact_conductance_oiled", DIMS_HTC);
        let r_dry = param_value(card, "contact_resistance_dry", DIMS_CONTACT_RESISTANCE);
        let r_oil = param_value(card, "contact_resistance_oiled", DIMS_CONTACT_RESISTANCE);
        assert!((h_dry * r_dry - 1.0).abs() <= 1e-4, "{slug} dry reciprocity");
        assert!((h_oil * r_oil - 1.0).abs() <= 1e-4, "{slug} oiled reciprocity");
        assert!(h_oil >= 3.0 * h_dry, "{slug} oil film conductance gain");
        assert!(param_value(card, "protein_adhesion_release_energy", DIMS_SURFACE_ENERGY) > 0.0);
        assert!(param_value(card, "surface_roughness_ra", DIMS_LENGTH) > 0.0);
        let t_max = param_value(card, "max_safe_temp_k", DIMS_TEMP);
        let (_, t_bound_hi) = card.validity.bound("T").expect("T bound");
        assert!((t_max - t_bound_hi).abs() <= 1e-6, "{slug} ceiling mismatch");
        clean_eps.insert(slug, eps_c);
        csf_water.insert(slug, csf);
    }

    // Exact Rohsenow (1952) stainless-steel finish and brass water-boiling constants.
    assert!((csf_water["cookware-ss304-ground-polished"] - 0.0080).abs() <= 1e-12);
    assert!((csf_water["cookware-ss316-etched"] - 0.0133).abs() <= 1e-12);
    assert!((csf_water["cookware-brass"] - 0.0060).abs() <= 1e-12);

    // Hard-chrome griddle cuts clean radiant emissivity >5x relative to bare cast iron.
    assert!(
        clean_eps["cookware-cast-iron-bare"] / clean_eps["cookware-chrome-griddle"] > 5.0,
        "chrome griddle must carry >5x lower clean IR emissivity than bare cast iron"
    );
    // Non-metallic vitreous/ceramic/glass surfaces carry high IR emissivity >= 0.85.
    assert!(clean_eps["cookware-enamel-porcelain"] >= 0.85);
    assert!(clean_eps["cookware-borosilicate-glass"] >= 0.90);
    assert!(clean_eps["cookware-cordierite-hearth"] >= 0.85);

    // Tin-lined copper hard physical melting ceiling at ITS-90 pure Sn melting point (505.08 K = 231.93 C).
    let (_, tin_pack) = load_named_pack("surfaces", "cookware-tin-lined-copper");
    let tin = find_model(&tin_pack, "surface");
    assert!((param_value(tin, "max_safe_temp_k", DIMS_TEMP) - 505.08).abs() <= 1e-9);
    assert!(tin.validity.contains(&BTreeMap::from([
        ("T".to_string(), 505.08),
        ("P_contact".to_string(), 1_000.0),
    ])));
    assert!(!tin.validity.contains(&BTreeMap::from([
        ("T".to_string(), 505.09),
        ("P_contact".to_string(), 1_000.0),
    ])));
}
