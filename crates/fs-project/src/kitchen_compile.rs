//! Deterministic L6 compiler from `fs_scenario::kitchen::KitchenAssembly` to a
//! verified, material-bound `CompiledKitchenBundle` (KM6.3).
//!
//! Uses only existing `fs-project` dependencies (`fs-scenario`, `fs-matdb`,
//! `fs-blake3`, `fs-evidence`) with zero `Cargo.toml`/`Cargo.lock` modifications,
//! enforcing Law V-L16 OEM sanitization, BLAKE3 card-digest binding, and ranked
//! closest-card diagnostics (Decalogue P10).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use fs_blake3::ContentHash;
use fs_evidence::ValidityDomain;
use fs_matdb::NormalizedModelPack;
use fs_scenario::kitchen::{
    KitchenAssembly, KitchenCompileDiagnostic, KitchenEpochPlan, KitchenIrError,
    assert_wire_oem_clean,
};

/// Verified catalog of compiled `fs-matdb` model packs indexed by pack ID.
#[derive(Debug, Clone, Default)]
pub struct KitchenCardCatalog {
    packs_by_id: BTreeMap<String, NormalizedModelPack>,
    packs_by_digest: BTreeMap<String, String>,
}

impl KitchenCardCatalog {
    /// Register a verified `NormalizedModelPack` into the compilation catalog.
    pub fn insert(&mut self, pack: NormalizedModelPack) {
        let digest_hex = pack.content_hash().to_hex();
        let pack_id = pack.pack_id().to_string();
        self.packs_by_digest.insert(digest_hex, pack_id.clone());
        self.packs_by_id.insert(pack_id, pack);
    }

    /// Look up a pack by its canonical `pack_id`.
    #[must_use]
    pub fn get_by_id(&self, pack_id: &str) -> Option<&NormalizedModelPack> {
        self.packs_by_id.get(pack_id)
    }

    /// Look up a pack by its 64-char lowercase hex BLAKE3 digest.
    #[must_use]
    pub fn get_by_digest(&self, digest_hex: &str) -> Option<&NormalizedModelPack> {
        let id = self.packs_by_digest.get(digest_hex)?;
        self.packs_by_id.get(id)
    }

    /// Rank up to `limit` closest verified pack IDs by token overlap + edit distance
    /// for actionable Decalogue P10 diagnostics.
    #[must_use]
    pub fn closest_pack_ids(&self, query: &str, limit: usize) -> Vec<String> {
        let q_low = query.to_ascii_lowercase();
        let mut scored: Vec<(usize, &str)> = self
            .packs_by_id
            .keys()
            .map(|k| {
                (
                    levenshtein_ascii(&q_low, &k.to_ascii_lowercase()),
                    k.as_str(),
                )
            })
            .collect();
        scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        scored
            .into_iter()
            .take(limit)
            .map(|(_, id)| format!("verified pack candidate: {id}"))
            .collect()
    }
}

/// Output of a deterministic, Law V-L16 verified kitchen compilation.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledKitchenBundle {
    /// Canonical, OEM-free RFC 8259 JSON representation of the assembly.
    pub canonical_wire_json: String,
    /// Domain-separated BLAKE3 digest of `canonical_wire_json`.
    pub assembly_hash: ContentHash,
    /// Lowered `TimeSignal` controls & KM6.2 epoch boundaries.
    pub epoch_plan: KitchenEpochPlan,
    /// Resolved `fs-matdb` pack hashes keyed by `food_pack_id` or card role.
    pub resolved_pack_hashes: BTreeMap<String, ContentHash>,
    /// Conservative intersection of ambient/batch validity domains across resolved packs.
    pub combined_validity: ValidityDomain,
}

/// Deterministically validate, resolve against `catalog`, sanitize under Law V-L16,
/// and lower a `KitchenAssembly` into a `CompiledKitchenBundle`.
pub fn compile_kitchen_assembly(
    assembly: &KitchenAssembly,
    catalog: &KitchenCardCatalog,
) -> Result<CompiledKitchenBundle, Vec<KitchenCompileDiagnostic>> {
    let mut diags = Vec::new();
    if let Err(validation_diags) = assembly.validate() {
        diags.extend(validation_diags);
    }

    let mut resolved_pack_hashes = BTreeMap::new();
    let mut combined_validity = ValidityDomain::unconstrained();

    for (i, batch) in assembly.batches.iter().enumerate() {
        let path = format!("$.batches[{i}]");
        match catalog.get_by_id(&batch.food_pack_id) {
            Some(pack) => {
                let actual_hex = pack.content_hash().to_hex();
                if actual_hex != batch.matdb_card_digest {
                    diags.push(KitchenCompileDiagnostic::error(
                        "MATDB_DIGEST_MISMATCH",
                        format!("{path}.matdb_card_digest"),
                        format!(
                            "batch {} pins digest {} for {} but catalog holds {actual_hex}",
                            batch.batch_id, batch.matdb_card_digest, batch.food_pack_id
                        ),
                        vec![format!("update matdb_card_digest to {actual_hex}")],
                    ));
                } else {
                    resolved_pack_hashes.insert(batch.food_pack_id.clone(), pack.content_hash());
                    let mut pack_validity = ValidityDomain::unconstrained();
                    for card in pack.models() {
                        pack_validity = pack_validity.intersect(&card.validity);
                    }
                    combined_validity = combined_validity.intersect(&pack_validity);
                    if pack_validity.is_empty() {
                        diags.push(KitchenCompileDiagnostic::error(
                            "OUT_OF_VALIDITY_DOMAIN",
                            path.clone(),
                            format!(
                                "pack {} has an empty intersected validity domain",
                                batch.food_pack_id
                            ),
                            vec![
                                "verify constitutive model validity bounds in the matdb pack"
                                    .to_string(),
                            ],
                        ));
                    } else {
                        if let Some((t_lo, t_hi)) = pack_validity.bound("T")
                            && (!batch.initial_temp_k.is_finite()
                                || batch.initial_temp_k < t_lo
                                || batch.initial_temp_k > t_hi)
                        {
                            diags.push(KitchenCompileDiagnostic::error(
                                "OUT_OF_VALIDITY_DOMAIN",
                                format!("{path}.initial_temp_k"),
                                format!(
                                    "batch {} initial_temp_k={:.2} K is outside pack {} validity T in [{t_lo:.2}, {t_hi:.2}] K",
                                    batch.batch_id, batch.initial_temp_k, batch.food_pack_id
                                ),
                                vec![format!(
                                    "set initial_temp_k within [{t_lo:.2}, {t_hi:.2}] K or bind a wider-domain pack"
                                )],
                            ));
                        }
                        if let Some((p_lo, p_hi)) = pack_validity.bound("P")
                            && (!assembly.ambient.barometric_pressure_pa.is_finite()
                                || assembly.ambient.barometric_pressure_pa < p_lo
                                || assembly.ambient.barometric_pressure_pa > p_hi)
                        {
                            diags.push(KitchenCompileDiagnostic::error(
                                "OUT_OF_VALIDITY_DOMAIN",
                                "$.ambient.barometric_pressure_pa",
                                format!(
                                    "ambient barometric_pressure_pa={:.2} Pa is outside pack {} validity P in [{p_lo:.2}, {p_hi:.2}] Pa",
                                    assembly.ambient.barometric_pressure_pa, batch.food_pack_id
                                ),
                                vec![format!(
                                    "keep barometric_pressure_pa within [{p_lo:.2}, {p_hi:.2}] Pa"
                                )],
                            ));
                        }
                    }
                }
            }
            None => {
                let mut suggestions = catalog.closest_pack_ids(&batch.food_pack_id, 3);
                if suggestions.is_empty() {
                    suggestions.push("load data/matdb/kitchen-v1/foods packs into catalog".into());
                }
                diags.push(KitchenCompileDiagnostic::error(
                    "UNKNOWN_FOOD_PACK",
                    format!("{path}.food_pack_id"),
                    format!(
                        "batch {} references unregistered food pack {:?}",
                        batch.batch_id, batch.food_pack_id
                    ),
                    suggestions,
                ));
            }
        }
    }

    if !resolved_pack_hashes.is_empty() && combined_validity.is_empty() {
        diags.push(KitchenCompileDiagnostic::error(
            "OUT_OF_VALIDITY_DOMAIN",
            "$.batches",
            "resolved matdb packs have a disjoint intersected validity domain",
            vec![
                "align food pack temperature/pressure validity ranges across co-compiled batches"
                    .to_string(),
            ],
        ));
    }

    if !diags.is_empty() {
        return Err(diags);
    }

    let canonical_wire_json = assembly.to_canonical_json().map_err(|e| match e {
        KitchenIrError::OemBrandLeak { .. } => vec![KitchenCompileDiagnostic::error(
            "OEM_BRAND_LEAK",
            "$",
            e.to_string(),
            vec!["strip all vendor brand strings from assembly identifiers".to_string()],
        )],
        other => vec![KitchenCompileDiagnostic::error(
            "WIRE_SERIALIZATION_REFUSED",
            "$",
            other.to_string(),
            vec!["remove forbidden OEM tokens or non-finite values".to_string()],
        )],
    })?;
    if let Err(e) = assert_wire_oem_clean(&canonical_wire_json) {
        return Err(vec![KitchenCompileDiagnostic::error(
            "OEM_BRAND_LEAK",
            "$",
            e.to_string(),
            vec!["strip all vendor brand strings from assembly identifiers".to_string()],
        )]);
    }
    let epoch_plan = assembly.lower_to_epoch_plan().map_err(|e| {
        vec![KitchenCompileDiagnostic::error(
            "EPOCH_LOWERING_REFUSED",
            "$.gestures",
            e.to_string(),
            vec!["fix gesture timeline triggers and references".to_string()],
        )]
    })?;

    Ok(CompiledKitchenBundle {
        assembly_hash: epoch_plan.assembly_hash,
        canonical_wire_json,
        epoch_plan,
        resolved_pack_hashes,
        combined_validity,
    })
}

fn levenshtein_ascii(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}
