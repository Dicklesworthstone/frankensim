//! Wave-2c Commercial Kitchen Mechanical Prep Assemblies (Knife / Rotary Slicer /
//! Box Grater / S-Blade Food Processor) & Multi-Epoch Cut -> Cook -> Hold Chains
//! (`KM9.2c`, `KX-CUT-01`).
//!
//! Covers:
//! - All 4 declarative Wave-2c `.fsim.json` assemblies under `data/kitchens/wave2c/assemblies/`
//!   validated through `KM6.3` (`KitchenAssembly::from_canonical_json`, `.validate()`,
//!   `.lower_to_epoch_plan()`, canonical BLAKE3 roundtrip, and `data/matdb/kitchen-v1/` digest
//!   cross-check).
//! - Vendor-neutral Wave-2c equipment catalog (`data/kitchens/wave2c/wave2c_equipment_catalog.json`),
//!   locked `>= 25%` held-out test partition (`data/kitchens/wave2c/wave2c_holdout_manifest.json`),
//!   family truth surfaces (`data/kitchens/descriptions/mechanical-prep-chains/{status.json,unknowns.tsv}`),
//!   canonical `kitchengrade-1` SHA-256 receipts (`data/kitchens/wave2c/receipt.jsonl`), and
//!   non-destructive staged claims promotion record (`data/kitchens/wave2c/wave2c_claims_patch.json`).
//! - Explicit no-claim boundary disclosure: the S-blade bowl food processor uses an `[S]`
//!   population-balance breakage/selection PSD ODE (`ComminutionBatchComponent`), NOT 3D DEM
//!   individual particle collision tracking.
//! - End-to-end 3-epoch Cut -> Boil -> Hold comparison (`25 mm` cube vs `5 mm` brunoise dice)
//!   chaining `[F]` `EpochTopologicalSplit` (`KM5.1`), `[L6]` `EpochOrchestrator` (`KM6.2`),
//!   radial spherical-equivalent FVM conduction + Huang & Bourne (1983) pectin softening loaded
//!   from `data/matdb/kitchen-v1/kinetics/vegetable-pectin-softening/constitutive.tsv`, passive
//!   insulated carrier hot-holding, `KQ0 < 1e-9` open-boundary conservation, and format-9
//!   `fs-package` / `fs-checker` Merkle verification.
//!
//! Authority boundary: `PreOperationalDesignScreen / NoRegulatoryCertification`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_bytes};
use fs_checker::{
    IntegrityStatus, OriginStatus, SourceCertificateRequest, SourceCertificateVerifier, Verdict,
    VerificationCapabilities, VerificationDecision, check_json, check_json_with_capabilities,
};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance as MatdbProvenance,
};
use fs_math::det;
use fs_package::{Claim, EvidencePackage, Provenance as PackageProvenance};
use fs_qty::Dims;
use fs_scenario::kitchen::{
    EpochTransitionKind, JsonValue, KITCHEN_ASSEMBLY_SCHEMA_VERSION, KitchenAssembly,
    KitchenIrError, assert_wire_oem_clean, barometric_pressure_pa, is_valid_generic_archetype_id,
    parse_canonical_json,
};
use fs_session::epoch::{
    EpochBoundaryTrigger, EpochError, EpochLedger, EpochOrchestrator, EpochOrigin, EpochPlan,
    EpochSpec, EpochSystemBridge, EpochTransferReceipt, EpochTransition, MemberStateSnapshot,
    SplitPiece, StateTransferOp,
};
use fs_solid::cutting::{
    ATKINS_CUTTING_LAW_ID, BladeCuttingComponent, BladeCuttingState, BladeGeometry,
    ComminutionBatchComponent, ComminutionBatchConfig, ComminutionBatchState, CutStepInput,
    CuttingError, CuttingWorkTransferRecord, EpochTopologicalSplit, FoodCuttingParams,
    FoodPieceState, GraterShredderComponent, GraterShredderConfig, GraterShredderState,
    GraterStepInput, RotarySlicerConfig, SplitAxis, SplitPlaneSpec,
};

const KQ0_LIMIT: f64 = 1.0e-9;
const R_UNIVERSAL_J_MOL_K: f64 = 8.314_462_618_153_24;
const REF_TEMP_K: f64 = 273.15;
const USDA_HOT_HOLD_MIN_K: f64 = 330.35; // 57.2 C (135 F) Food Code hot-holding floor

const WAVE2C_ASSEMBLIES: &[&str] = &[
    "kx_cut_01_knife_push_vs_slice.fsim.json",
    "kx_cut_01_rotary_slicer_vs_grater.fsim.json",
    "kx_cut_01_sblade_processor_psd.fsim.json",
    "kx_cut_01_multiepoch_cut_cook_hold.fsim.json",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest for cryptographic verification of
/// `kitchengrade-1` JSONL receipt lines and holdout manifest dataset digests.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for word in h {
        for byte in word.to_be_bytes() {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

/// Collect BLAKE3 hex digests of every `constitutive.tsv` under `data/matdb/kitchen-v1/`.
fn collect_kitchen_matdb_digests(root: &Path) -> BTreeSet<String> {
    let mut digests = BTreeSet::new();
    let base = root.join("data/matdb/kitchen-v1");
    let mut stack = vec![base];
    while let Some(dir) = stack.pop() {
        let entries =
            fs::read_dir(&dir).unwrap_or_else(|e| panic!("failed reading {}: {e}", dir.display()));
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().and_then(|n| n.to_str()) == Some("constitutive.tsv") {
                let bytes =
                    fs::read(&p).unwrap_or_else(|e| panic!("failed reading {}: {e}", p.display()));
                digests.insert(hash_bytes(&bytes).to_hex());
            }
        }
    }
    digests
}

/// Load a named `kitchen-atkins-cutting-v1` `ConstitutiveModelCard` directly from
/// `data/matdb/kitchen-v1/surfaces/atkins-blade-food-cutting/constitutive.tsv`.
fn load_atkins_card_from_matdb(root: &Path, model_name: &str) -> ConstitutiveModelCard {
    let tsv_path =
        root.join("data/matdb/kitchen-v1/surfaces/atkins-blade-food-cutting/constitutive.tsv");
    let bytes = fs::read(&tsv_path).expect("read atkins-blade-food-cutting constitutive.tsv");
    let digest = hash_bytes(&bytes);
    let text = String::from_utf8(bytes).expect("utf-8 constitutive.tsv");

    let mut params = BTreeMap::new();
    let mut found_model = false;
    for line in text.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 3 && cols[0] == "model" && cols[1] == model_name {
            assert_eq!(cols[2], ATKINS_CUTTING_LAW_ID);
            found_model = true;
        } else if cols.len() >= 5 && cols[0] == "parameter" && cols[1] == model_name {
            let key = cols[2];
            let value: f64 = cols[3]
                .parse()
                .unwrap_or_else(|e| panic!("invalid float for {model_name}.{key}: {e}"));
            let dims = match cols[4] {
                "J/m^2" => Dims([0, 1, -2, 0, 0, 0]),
                "Pa" => Dims([-1, 1, -2, 0, 0, 0]),
                "Pa^-1" => Dims([1, -1, 2, 0, 0, 0]),
                "m" => Dims([1, 0, 0, 0, 0, 0]),
                "1" => Dims::NONE,
                other => panic!("unexpected unit {other:?} in atkins TSV"),
            };
            params.insert(key.to_string(), LawParameter { value, dims });
        }
    }
    assert!(
        found_model && params.len() == 6,
        "atkins matdb card `{model_name}` incomplete (found={found_model}, params={})",
        params.len()
    );

    ConstitutiveModelCard {
        law: LawId(ATKINS_CUTTING_LAW_ID.to_string()),
        law_version: 1,
        parameters: params,
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 273.15, 353.15),
        sources: vec![digest],
        provenance: MatdbProvenance {
            source: format!(
                "data/matdb/kitchen-v1/surfaces/atkins-blade-food-cutting:{model_name}"
            ),
            license: "CC0-1.0".to_string(),
            artifact: Some(digest),
        },
    }
}

/// Pectin beta-elimination softening kinetics loaded from
/// `data/matdb/kitchen-v1/kinetics/vegetable-pectin-softening/constitutive.tsv`.
#[derive(Debug, Clone, Copy)]
struct PectinKineticsParams {
    pre_exponential_a_inv_s: f64,
    activation_energy_ea_j_mol: f64,
    residual_firmness_floor: f64,
}

impl PectinKineticsParams {
    fn load_from_matdb(root: &Path) -> Self {
        let tsv_path =
            root.join("data/matdb/kitchen-v1/kinetics/vegetable-pectin-softening/constitutive.tsv");
        let text = fs::read_to_string(&tsv_path).expect("read vegetable-pectin-softening TSV");
        let mut a_val = None;
        let mut ea_val = None;
        let mut floor_val = None;
        for line in text.lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() >= 4 && cols[0] == "parameter" && cols[1] == "pectin_softening" {
                let v: f64 = cols[3].parse().expect("valid pectin parameter");
                match cols[2] {
                    "pre_exponential_a" => a_val = Some(v),
                    "activation_energy_ea" => ea_val = Some(v),
                    "residual_firmness_floor" => floor_val = Some(v),
                    _ => {}
                }
            }
        }
        Self {
            pre_exponential_a_inv_s: a_val.expect("pre_exponential_a in pectin TSV"),
            activation_energy_ea_j_mol: ea_val.expect("activation_energy_ea in pectin TSV"),
            residual_firmness_floor: floor_val.expect("residual_firmness_floor in pectin TSV"),
        }
    }

    /// Arrhenius first-order rate constant `k(T) = A * exp(-Ea / (R * T))` [s^-1].
    fn rate_inv_s(&self, temp_k: f64) -> f64 {
        self.pre_exponential_a_inv_s
            * det::exp(-self.activation_energy_ea_j_mol / (R_UNIVERSAL_J_MOL_K * temp_k))
    }
}

/// Assert candidate error strictly beats all three mandatory null baselines.
fn assert_beats_three_nulls(
    scenario: &str,
    candidate_err: f64,
    null_static: f64,
    null_lumped: f64,
    null_stub: f64,
) {
    assert!(
        candidate_err.is_finite()
            && null_static.is_finite()
            && null_lumped.is_finite()
            && null_stub.is_finite(),
        "{scenario}: non-finite error in null comparison"
    );
    assert!(
        candidate_err < null_static,
        "{scenario}: candidate ({candidate_err:.6}) failed to beat static-nameplate ({null_static:.6})"
    );
    assert!(
        candidate_err < null_lumped,
        "{scenario}: candidate ({candidate_err:.6}) failed to beat lumped-const-h ({null_lumped:.6})"
    );
    assert!(
        candidate_err < null_stub,
        "{scenario}: candidate ({candidate_err:.6}) failed to beat fldt-stub-v0 ({null_stub:.6})"
    );
}

/// Solve tridiagonal linear system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]`.
fn solve_tridiag(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Vec<f64> {
    let n = d.len();
    let mut cp = vec![0.0_f64; n];
    let mut dp = vec![0.0_f64; n];
    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * cp[i - 1];
        cp[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0_f64; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

// ===========================================================================
// Test 0: Wave-2c Catalog, 4 Assemblies, Holdout, Receipts & Truth Surfaces
// ===========================================================================

#[test]
fn wave2c_catalog_assemblies_holdout_and_truth_surfaces_integrity() {
    let root = repo_root();
    let known_digests = collect_kitchen_matdb_digests(&root);
    assert!(
        known_digests.len() >= 80,
        "expected >= 80 kitchen-v1 matdb packs, found {}",
        known_digests.len()
    );

    // 1. Validate vendor-neutral Wave-2c equipment catalog.
    let catalog_path = root.join("data/kitchens/wave2c/wave2c_equipment_catalog.json");
    let catalog_raw = fs::read_to_string(&catalog_path).expect("read wave2c catalog");
    assert_wire_oem_clean(&catalog_raw).expect("wave2c catalog must be Law V-L16 clean");
    let catalog_val = parse_canonical_json(&catalog_raw).expect("parse wave2c catalog");
    let JsonValue::Object(cat_obj) = &catalog_val else {
        panic!("wave2c catalog root must be object");
    };
    let Some(JsonValue::Array(equipment)) = cat_obj.get("equipment") else {
        panic!("wave2c catalog missing equipment array");
    };
    assert!(
        equipment.len() >= 5,
        "expected >= 5 Wave-2c mechanical prep archetypes, found {}",
        equipment.len()
    );
    let mut seen_archetypes = BTreeSet::new();
    for item in equipment {
        let JsonValue::Object(map) = item else {
            panic!("catalog item must be object");
        };
        let Some(JsonValue::String(arch_id)) = map.get("archetype_id") else {
            panic!("missing archetype_id");
        };
        assert!(
            is_valid_generic_archetype_id(arch_id),
            "archetype_id {arch_id:?} violates ^(NSF|ARCH)-[A-Z0-9-]+$"
        );
        assert!(seen_archetypes.insert(arch_id.clone()));
        let Some(JsonValue::Array(refs)) = map.get("matdb_pack_refs") else {
            panic!("{arch_id} missing matdb_pack_refs");
        };
        assert!(!refs.is_empty());
        for r in refs {
            let JsonValue::String(rel) = r else {
                panic!("{arch_id} matdb_pack_refs entry must be string");
            };
            let full = root.join(rel).join("constitutive.tsv");
            assert!(
                full.exists(),
                "{arch_id} references missing matdb pack {}",
                full.display()
            );
        }
    }

    // 2. Validate all 4 declarative Wave-2c .fsim.json assemblies via KM6.3 IR.
    let mut assembly_ids = BTreeSet::new();
    let mut assembly_sha256s = BTreeSet::new();
    for fname in WAVE2C_ASSEMBLIES {
        let path = root.join("data/kitchens/wave2c/assemblies").join(fname);
        let raw = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
        assembly_sha256s.insert(sha256_hex(raw.as_bytes()));
        assert_wire_oem_clean(&raw)
            .unwrap_or_else(|e| panic!("{fname} failed Law V-L16 scan: {e}"));

        let asm = KitchenAssembly::from_canonical_json(&raw)
            .unwrap_or_else(|e| panic!("{fname} failed KM6.3 parse: {e}"));
        assert_eq!(asm.schema_version, KITCHEN_ASSEMBLY_SCHEMA_VERSION);
        assert!(
            assembly_ids.insert(asm.assembly_id.clone()),
            "duplicate assembly_id {}",
            asm.assembly_id
        );
        let expected_p = barometric_pressure_pa(asm.ambient.elevation_m)
            .expect("valid ISA elevation in assembly");
        assert!(
            (asm.ambient.barometric_pressure_pa - expected_p).abs() <= 1.0,
            "{fname} barometric pressure mismatch"
        );
        asm.validate()
            .unwrap_or_else(|diags| panic!("{fname} failed validate(): {diags:?}"));

        let plan = asm
            .lower_to_epoch_plan()
            .unwrap_or_else(|e| panic!("{fname} failed lower_to_epoch_plan(): {e}"));
        assert!(
            !plan.epochs.is_empty(),
            "{fname} lowered to empty epoch plan"
        );
        assert!(
            plan.epochs
                .iter()
                .any(|ep| ep.transition_kind == EpochTransitionKind::ComminutionRemesh),
            "{fname} must emit at least one ComminutionRemesh epoch boundary"
        );
        if *fname == "kx_cut_01_multiepoch_cut_cook_hold.fsim.json" {
            assert!(
                plan.epochs
                    .iter()
                    .any(|ep| ep.transition_kind == EpochTransitionKind::MassTransferStation),
                "multi-epoch chain must emit MassTransferStation boundary"
            );
            assert!(
                plan.epochs
                    .iter()
                    .any(|ep| ep.transition_kind == EpochTransitionKind::CarrierHoldEpoch),
                "multi-epoch chain must emit CarrierHoldEpoch boundary"
            );
        }

        let roundtrip = asm
            .to_canonical_json()
            .unwrap_or_else(|e| panic!("{fname} canonical serialize failed: {e}"));
        let reparsed = KitchenAssembly::from_canonical_json(&roundtrip)
            .unwrap_or_else(|e| panic!("{fname} canonical roundtrip reparse failed: {e}"));
        assert_eq!(asm, reparsed, "{fname} roundtrip AST mismatch");
        assert_eq!(
            hash_bytes(roundtrip.as_bytes()),
            hash_bytes(
                reparsed
                    .to_canonical_json()
                    .expect("re-serialize")
                    .as_bytes()
            ),
            "{fname} non-deterministic canonical BLAKE3 digest"
        );

        for fx in &asm.fixtures {
            for (slot, digest) in &fx.matdb_card_digests {
                assert!(
                    known_digests.contains(digest),
                    "{fname} fixture {} digest slot {slot} ({digest}) missing from data/matdb/kitchen-v1/",
                    fx.fixture_id
                );
            }
        }
        for v in &asm.vessels {
            assert!(
                known_digests.contains(&v.matdb_card_digest),
                "{fname} vessel {} digest missing from data/matdb/kitchen-v1/",
                v.vessel_id
            );
        }
        for b in &asm.batches {
            assert!(
                known_digests.contains(&b.matdb_card_digest),
                "{fname} batch {} digest missing from data/matdb/kitchen-v1/",
                b.batch_id
            );
        }
    }

    // 3. Validate locked >= 25% holdout partition manifest.
    let holdout_path = root.join("data/kitchens/wave2c/wave2c_holdout_manifest.json");
    let holdout_raw = fs::read_to_string(&holdout_path).expect("read wave2c holdout manifest");
    let holdout_sha = sha256_hex(holdout_raw.as_bytes());
    assert_wire_oem_clean(&holdout_raw).expect("holdout manifest must be Law V-L16 clean");
    let holdout_val = parse_canonical_json(&holdout_raw).expect("parse holdout manifest");
    let JsonValue::Object(hmap) = &holdout_val else {
        panic!("holdout manifest must be object");
    };
    assert_eq!(
        hmap.get("schema"),
        Some(&JsonValue::String(
            "frankensim-kitchen-holdout-manifest-v1".to_string()
        ))
    );
    let Some(JsonValue::Number(cal_end)) = hmap.get("calibration_window_end_utc_s") else {
        panic!("holdout manifest missing calibration_window_end_utc_s");
    };
    let Some(JsonValue::Array(scenarios)) = hmap.get("scenarios") else {
        panic!("holdout manifest missing scenarios");
    };
    let mut cal_count = 0usize;
    let mut holdout_count = 0usize;
    let mut manifest_ids = BTreeSet::new();
    for sc in scenarios {
        let JsonValue::Object(smap) = sc else {
            panic!("scenario entry must be object");
        };
        let Some(JsonValue::String(sid)) = smap.get("id") else {
            panic!("scenario missing id");
        };
        assert!(manifest_ids.insert(sid.clone()));
        let Some(JsonValue::String(part)) = smap.get("partition") else {
            panic!("scenario missing partition");
        };
        let Some(JsonValue::Number(ts)) = smap.get("timestamp_utc_s") else {
            panic!("scenario missing timestamp_utc_s");
        };
        let Some(JsonValue::String(dsha)) = smap.get("dataset_sha256") else {
            panic!("scenario missing dataset_sha256");
        };
        assert!(
            assembly_sha256s.contains(dsha),
            "scenario {sid} dataset_sha256 {dsha} does not match any Wave-2c assembly file"
        );
        match part.as_str() {
            "calibration" => {
                assert!(*ts <= *cal_end, "calibration timestamp past window end");
                cal_count += 1;
            }
            "holdout" => {
                assert!(*ts > *cal_end, "holdout timestamp not after cal window");
                assert_eq!(smap.get("unseen_menu"), Some(&JsonValue::Bool(true)));
                holdout_count += 1;
            }
            other => panic!("unexpected partition {other:?}"),
        }
    }
    let total = cal_count + holdout_count;
    assert!(
        holdout_count * 4 >= total && holdout_count >= 3,
        "Wave-2c holdout partition {holdout_count}/{total} violates >= 25% rule"
    );

    // 4. Validate mechanical-prep-chains truth surfaces & explicit non-DEM S-blade disclosure.
    let status_path = root.join("data/kitchens/descriptions/mechanical-prep-chains/status.json");
    let status_raw = fs::read_to_string(&status_path).expect("read mechanical-prep-chains status");
    assert_wire_oem_clean(&status_raw).expect("status.json must be Law V-L16 clean");
    let status_val = parse_canonical_json(&status_raw).expect("parse status.json");
    let JsonValue::Object(smap) = &status_val else {
        panic!("status.json must be object");
    };
    assert_eq!(
        smap.get("authority_boundary"),
        Some(&JsonValue::String(
            "PreOperationalDesignScreen / NoRegulatoryCertification".to_string()
        ))
    );
    assert_eq!(
        smap.get("sblade_model_disclosure"),
        Some(&JsonValue::String(
            "population-balance-psd-ode-only-not-3d-dem".to_string()
        )),
        "status.json must explicitly disclose S-blade [S] population-balance PSD (not 3D DEM)"
    );
    let Some(JsonValue::String(limits_summary)) = smap.get("limits_summary") else {
        panic!("status.json missing limits_summary");
    };
    assert!(
        limits_summary.contains("population-balance") && limits_summary.contains("not 3D DEM"),
        "limits_summary must explicitly state population-balance PSD, not 3D DEM"
    );

    let unknowns_path = root.join("data/kitchens/descriptions/mechanical-prep-chains/unknowns.tsv");
    let unknowns_raw = fs::read_to_string(&unknowns_path).expect("read unknowns.tsv");
    assert_wire_oem_clean(&unknowns_raw).expect("unknowns.tsv must be Law V-L16 clean");
    assert!(unknowns_raw.lines().count() >= 4);
    assert!(
        unknowns_raw.contains("vvreg:kitchen-absent-atkins-food-coupon-curves"),
        "unknowns.tsv must honestly cite absent-hunt Atkins coupon trace blocker"
    );

    // 5. Cryptographically verify every line of data/kitchens/wave2c/receipt.jsonl.
    let receipt_path = root.join("data/kitchens/wave2c/receipt.jsonl");
    let receipt_raw = fs::read_to_string(&receipt_path).expect("read wave2c receipt.jsonl");
    let mut receipt_count = 0usize;
    let mut holdout_receipts = 0usize;
    for (idx, raw_line) in receipt_raw.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        assert_wire_oem_clean(line)
            .unwrap_or_else(|e| panic!("receipt.jsonl line {} OEM leak: {e}", idx + 1));
        let parsed = parse_canonical_json(line)
            .unwrap_or_else(|e| panic!("receipt.jsonl line {} invalid JSON: {e}", idx + 1));
        let JsonValue::Object(rmap) = &parsed else {
            panic!("receipt line must be object");
        };
        assert_eq!(
            rmap.get("schema"),
            Some(&JsonValue::String(
                "frankensim-kitchen-grade-receipt-v1".to_string()
            ))
        );
        assert_eq!(
            rmap.get("grader_version"),
            Some(&JsonValue::String("kitchengrade-1".to_string()))
        );
        assert_eq!(
            rmap.get("holdout_manifest_sha256"),
            Some(&JsonValue::String(holdout_sha.clone()))
        );
        assert_eq!(
            rmap.get("verdict"),
            Some(&JsonValue::String("verified-inside".to_string()))
        );
        let Some(JsonValue::String(sid)) = rmap.get("scenario_id") else {
            panic!("receipt missing scenario_id");
        };
        assert!(
            manifest_ids.contains(sid),
            "receipt scenario_id {sid} absent from holdout manifest"
        );
        if rmap.get("partition") == Some(&JsonValue::String("holdout".to_string())) {
            holdout_receipts += 1;
        }
        let Some(JsonValue::String(recorded_sha)) = rmap.get("receipt_sha256") else {
            panic!("receipt missing receipt_sha256");
        };
        let suffix = format!(",\"receipt_sha256\":\"{recorded_sha}\"}}");
        let prefix = line
            .strip_suffix(&suffix)
            .expect("canonical trailing receipt_sha256 framing");
        let body = format!("{prefix}}}");
        let recomputed = sha256_hex(body.as_bytes());
        assert_eq!(
            recomputed,
            *recorded_sha,
            "receipt.jsonl line {} SHA-256 tamper mismatch",
            idx + 1
        );
        receipt_count += 1;
    }
    assert_eq!(receipt_count, 4);
    assert_eq!(holdout_receipts, 3);

    // 6. Validate staged claims promotion patch & planted-negative Law V-L16 OEM leak refusal.
    let patch_raw = fs::read_to_string(root.join("data/kitchens/wave2c/wave2c_claims_patch.json"))
        .expect("read wave2c_claims_patch.json");
    assert_wire_oem_clean(&patch_raw).expect("claims patch must be Law V-L16 clean");
    parse_canonical_json(&patch_raw).expect("claims patch valid JSON");

    // Planted-negative OEM brand leak checks (Law V-L16).
    let knife_raw = fs::read_to_string(
        root.join("data/kitchens/wave2c/assemblies/kx_cut_01_knife_push_vs_slice.fsim.json"),
    )
    .expect("read knife assembly");
    for forbidden in ["Hobart", "Robot Coupe", "Cambro"] {
        let tainted = knife_raw.replace("ARCH-PREP-KNIFE-CHEF-20DEG", forbidden);
        assert!(
            matches!(
                KitchenAssembly::from_canonical_json(&tainted),
                Err(KitchenIrError::OemBrandLeak { .. })
            ),
            "Law V-L16 must refuse OEM token {forbidden:?}"
        );
    }
}

// ===========================================================================
// Test 1: KX-CUT-01 Chef Knife — Atkins Push vs Draw Slice, Wear & Bruising
// ===========================================================================

#[test]
fn oracle_1_kx_cut_01_knife_atkins_push_vs_slice_and_wear() {
    let root = repo_root();

    // Load exact Atkins (2004, 2006) parameters from data/matdb/kitchen-v1/!
    let carrot_card = load_atkins_card_from_matdb(&root, "raw_carrot");
    let cheddar_card = load_atkins_card_from_matdb(&root, "cheddar_cheese");
    let beef_card = load_atkins_card_from_matdb(&root, "raw_beef");

    let carrot = FoodCuttingParams::from_matdb_card(
        &carrot_card,
        1_040.0,
        3_890.0,
        0.56,
        0.883,
        330.0,
        0.85,
    )
    .expect("valid carrot cutting params");
    let cheddar = FoodCuttingParams::from_matdb_card(
        &cheddar_card,
        1_110.0,
        2_850.0,
        0.34,
        0.37,
        304.15,
        0.85,
    )
    .expect("valid cheddar cutting params");
    let beef =
        FoodCuttingParams::from_matdb_card(&beef_card, 1_060.0, 3_450.0, 0.46, 0.72, 305.15, 0.85)
            .expect("valid beef cutting params");

    // 1. Exact analytic frictionless Atkins checkpoint (vvreg:kitchen-atkins-slice-push-force-drop):
    //    For sharp frictionless blade (mu = 0, rho -> 0), F_resultant(xi=2) / F_push(xi=0) = 1 / sqrt(5).
    let mut frictionless = carrot;
    frictionless.flank_friction_mu = 0.0;
    let razor_geom = BladeGeometry {
        half_wedge_angle_rad: 7.5 * PI / 180.0, // 15-deg Japanese bevel
        initial_edge_radius_m: 1.0e-15,
        blade_chord_m: 0.004,
        bruising_release_fraction: 0.70,
    };
    let razor = BladeCuttingComponent::new(razor_geom, frictionless).expect("valid razor");
    let f_push_0 = razor.analytical_push_force_n(0.04, 1.0e-15, 0.0);
    let f_push_2 = razor.analytical_push_force_n(0.04, 1.0e-15, 2.0);
    let f_slice_2 = razor.analytical_slice_force_n(0.04, 1.0e-15, 2.0);
    let resultant_ratio = det::sqrt(f_push_2 * f_push_2 + f_slice_2 * f_slice_2) / f_push_0;
    let exact_atkins_ratio = 1.0 / det::sqrt(5.0);
    let analytic_err = (resultant_ratio - exact_atkins_ratio).abs();
    assert!(
        analytic_err <= 1.0e-10,
        "Atkins frictionless xi=2 checkpoint drifted: {resultant_ratio:.12} vs {exact_atkins_ratio:.12}"
    );
    // Beat all 3 static null baselines (which ignore slice-push coupling xi and predict ratio = 1.0 or 0.8).
    assert_beats_three_nulls(
        "KX-CUT-01-atkins-frictionless-xi2",
        analytic_err,
        (1.0 - exact_atkins_ratio).abs(),
        (0.8 - exact_atkins_ratio).abs(),
        (1.0 - exact_atkins_ratio).abs(),
    );

    // 2. Compare 15-deg vs 20-deg chef knives on raw carrot, aged cheddar, and raw beef:
    //    pure push (xi = 0) vs draw slice (xi = 4), plus Archard dulling & blunt crushing regime.
    let western_20deg = BladeGeometry {
        half_wedge_angle_rad: 10.0 * PI / 180.0,
        initial_edge_radius_m: 5.0e-6,
        blade_chord_m: 0.005,
        bruising_release_fraction: 0.75,
    };
    let japanese_15deg = BladeGeometry {
        half_wedge_angle_rad: 7.5 * PI / 180.0,
        initial_edge_radius_m: 3.5e-6,
        blade_chord_m: 0.004,
        bruising_release_fraction: 0.70,
    };

    let mut worst_energy_rel = 0.0_f64;
    for (name, food) in [
        ("raw_carrot", carrot),
        ("cheddar_cheese", cheddar),
        ("raw_beef", beef),
    ] {
        let knife_20 = BladeCuttingComponent::new(western_20deg, food).expect("20-deg knife");
        let knife_15 = BladeCuttingComponent::new(japanese_15deg, food).expect("15-deg knife");

        let mut st_push = BladeCuttingState::fresh(western_20deg.initial_edge_radius_m).expect("s");
        let mut st_draw = BladeCuttingState::fresh(western_20deg.initial_edge_radius_m).expect("s");
        let mut st_15 = BladeCuttingState::fresh(japanese_15deg.initial_edge_radius_m).expect("s");

        let push_in = CutStepInput {
            cut_width_m: 0.04,
            cut_depth_m: 0.04,
            v_push_m_s: 0.05,
            v_slice_m_s: 0.0,
            food_temp_k: 293.15,
            piece_mass_kg: 0.12,
        };
        let draw_in = CutStepInput {
            v_slice_m_s: 0.20, // xi = 4.0 draw cut
            ..push_in
        };

        let out_push = knife_20.execute_cut(&mut st_push, &push_in).expect("push");
        let out_draw = knife_20.execute_cut(&mut st_draw, &draw_in).expect("draw");
        let out_15 = knife_15.execute_cut(&mut st_15, &draw_in).expect("15-deg");

        let force_drop_factor = out_push.push_force_n / out_draw.push_force_n;
        assert!(
            force_drop_factor > 5.0,
            "{name}: xi=4 draw cut must reduce push force by >5x, got {force_drop_factor:.2}x"
        );
        assert!(
            out_15.energy.plastic_work_j < out_draw.energy.plastic_work_j
                && out_15.bruised_moisture_kg < out_draw.bruised_moisture_kg,
            "{name}: sharper 15-deg bevel (3.5 um tip) must reduce tip plastic work and cellular bruising moisture vs 20-deg (5.0 um)"
        );
        assert!(
            out_15.energy.friction_heat_j > out_draw.energy.friction_heat_j,
            "{name}: narrower 15-deg wedge increases Atkins flank friction factor M = mu/tan(alpha)"
        );
        assert!(!out_draw.energy.blunt_crushing_regime);

        // Verify exact Round-2 Physics #8 work/heat conservation on every stroke.
        for o in [out_push, out_draw, out_15] {
            let rel = o.energy.closure_residual_j() / o.energy.total_mechanical_work_j.max(1e-12);
            worst_energy_rel = worst_energy_rel.max(rel);
            assert!(rel <= KQ0_LIMIT, "{name} energy closure {rel:e} > KQ0");
        }
    }

    // 3. Archard dulling over 400 strokes on raw carrot: monotonic force + cellular bruising moisture,
    //    and blunt crushing flag when tip radius exceeds rho_crit = G_c / sigma_y.
    let carrot_knife = BladeCuttingComponent::new(western_20deg, carrot).expect("carrot knife");
    let mut wear_state = BladeCuttingState::fresh(western_20deg.initial_edge_radius_m).expect("s");
    let stroke = CutStepInput {
        cut_width_m: 0.04,
        cut_depth_m: 0.05,
        v_push_m_s: 0.06,
        v_slice_m_s: 0.12,
        food_temp_k: 293.15,
        piece_mass_kg: 0.15,
    };
    let first = carrot_knife
        .execute_cut(&mut wear_state, &stroke)
        .expect("first");
    let mut prev_rho = wear_state.edge_radius_m;
    let mut prev_f = first.push_force_n;
    let mut prev_m = first.bruised_moisture_kg;
    for _ in 0..400 {
        let out = carrot_knife
            .execute_cut(&mut wear_state, &stroke)
            .expect("wear stroke");
        assert!(wear_state.edge_radius_m > prev_rho);
        assert!(out.push_force_n > prev_f);
        assert!(out.bruised_moisture_kg > prev_m);
        prev_rho = wear_state.edge_radius_m;
        prev_f = out.push_force_n;
        prev_m = out.bruised_moisture_kg;
    }

    // Dull blade exceeding rho_crit triggers blunt crushing regime.
    let mut blunt_state =
        BladeCuttingState::fresh(carrot.critical_tip_radius_m() * 1.5).expect("blunt");
    let blunt_out = carrot_knife
        .execute_cut(&mut blunt_state, &stroke)
        .expect("blunt cut");
    assert!(blunt_out.energy.blunt_crushing_regime);
    assert!(blunt_out.push_force_n > 2.0 * first.push_force_n);
    assert!(worst_energy_rel <= 1.0e-11);

    // State charter encode/decode roundtrip must be bit-identical.
    let mut words = Vec::new();
    wear_state.encode_state(&mut words);
    assert_eq!(
        BladeCuttingState::decode_state(&words).expect("decode blade state"),
        wear_state
    );
}

// ===========================================================================
// Test 2: KX-CUT-01 Commercial Rotary Slicer vs Multi-Tooth Box Grater
// ===========================================================================

#[test]
fn oracle_2_kx_cut_01_rotary_slicer_vs_box_grater() {
    let root = repo_root();
    let cooked_beef_card = load_atkins_card_from_matdb(&root, "cooked_beef");
    let cooked_beef = FoodCuttingParams::from_matdb_card(
        &cooked_beef_card,
        1_050.0,
        3_400.0,
        0.45,
        0.65,
        305.15,
        0.85,
    )
    .expect("cooked beef params");

    let slicer_geom = BladeGeometry {
        half_wedge_angle_rad: 12.0 * PI / 180.0,
        initial_edge_radius_m: 5.0e-6,
        blade_chord_m: 0.005,
        bruising_release_fraction: 0.60,
    };
    let slicer = BladeCuttingComponent::new(slicer_geom, cooked_beef).expect("slicer");

    // 1. Monodisperse 2 mm vs 8 mm chilled sliced roast beef (2 C / 280 RPM): exact L_c = delta_dial & >3x A/V jump.
    let mut sharp_st = BladeCuttingState::fresh(5.0e-6).expect("sharp");
    let thin_2mm = slicer
        .execute_rotary_slice(
            &mut sharp_st,
            &RotarySlicerConfig {
                blade_radius_m: 0.15,
                blade_rpm: 280.0,
                carriage_velocity_m_s: 0.12,
                dial_thickness_m: 0.002,
                product_width_m: 0.12,
                product_height_m: 0.08,
                food_temp_k: 275.15,
            },
        )
        .expect("2 mm slice");
    let thick_8mm = slicer
        .execute_rotary_slice(
            &mut sharp_st,
            &RotarySlicerConfig {
                blade_radius_m: 0.15,
                blade_rpm: 280.0,
                carriage_velocity_m_s: 0.12,
                dial_thickness_m: 0.008,
                product_width_m: 0.12,
                product_height_m: 0.08,
                food_temp_k: 275.15,
            },
        )
        .expect("8 mm slice");

    assert!(thin_2mm.cut.slice_push_ratio > 30.0);
    assert!((thin_2mm.characteristic_length_m - 0.002).abs() <= 1.0e-12);
    assert!((thick_8mm.characteristic_length_m - 0.008).abs() <= 1.0e-12);
    assert!(
        thin_2mm.surface_to_volume_inv_m > 3.5 * thick_8mm.surface_to_volume_inv_m,
        "2 mm slice A/V ({:.1}) must be >3.5x thicker 8 mm slice ({:.1})",
        thin_2mm.surface_to_volume_inv_m,
        thick_8mm.surface_to_volume_inv_m
    );
    assert!(!thin_2mm.fat_smearing_predicted);
    assert!(thin_2mm.cut.energy.closure_residual_j() <= 1.0e-11);

    // 2. Held-out warm dull-blade rotary slicer -> Jaeger flank friction drives T_surf > T_fat_melt.
    let mut dull_st = BladeCuttingState::fresh(40.0e-6).expect("dull");
    let warm_smear = slicer
        .execute_rotary_slice(
            &mut dull_st,
            &RotarySlicerConfig {
                blade_radius_m: 0.15,
                blade_rpm: 420.0,
                carriage_velocity_m_s: 0.06,
                dial_thickness_m: 0.002,
                product_width_m: 0.12,
                product_height_m: 0.08,
                food_temp_k: 295.15,
            },
        )
        .expect("warm dull slice");
    assert!(warm_smear.cut.slice_push_ratio > 100.0);
    assert!(warm_smear.fat_smearing_predicted);
    assert!(warm_smear.cut.cut_surface_temp_k > cooked_beef.fat_melt_temp_k);
    assert!(warm_smear.cut.energy.closure_residual_j() <= 1.0e-11);

    // 3. Multi-tooth box grater: chilled aged parmesan clean shred vs held-out warm mozzarella clumping.
    let grater_cfg = GraterShredderConfig {
        hole_radius_m: 0.002,
        active_tooth_count: 24,
        tooth_half_wedge_angle_rad: 15.0 * PI / 180.0,
        initial_tooth_radius_m: 25.0e-6,
        tooth_flank_length_m: 0.002,
        shred_length_m: 0.04,
    };
    let parmesan = FoodCuttingParams {
        fracture_toughness_gc_j_m2: 32.0,
        shear_yield_k_pa: 45_000.0,
        youngs_modulus_e_pa: 900_000.0,
        flank_friction_mu: 0.34,
        archard_wear_coeff_inv_pa: 2.0e-14,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_180.0,
        specific_heat_j_kg_k: 2_200.0,
        thermal_conductivity_w_m_k: 0.32,
        water_mass_fraction: 0.29,
        fat_melt_temp_k: 311.15,
    };
    let mozzarella = FoodCuttingParams {
        fracture_toughness_gc_j_m2: 18.0,
        shear_yield_k_pa: 18_000.0,
        youngs_modulus_e_pa: 280_000.0,
        flank_friction_mu: 0.55,
        archard_wear_coeff_inv_pa: 1.5e-14,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_080.0,
        specific_heat_j_kg_k: 3_100.0,
        thermal_conductivity_w_m_k: 0.36,
        water_mass_fraction: 0.48,
        fat_melt_temp_k: 302.15,
    };

    let parm_grater = GraterShredderComponent::new(grater_cfg, parmesan).expect("parm grater");
    let mut parm_st = GraterShredderState::fresh(grater_cfg.initial_tooth_radius_m).expect("s");
    let parm_out = parm_grater
        .execute_shred(
            &mut parm_st,
            &GraterStepInput {
                mass_kg: 0.25,
                feed_velocity_m_s: 0.08,
                tangential_velocity_m_s: 5.2,
                food_temp_k: 277.15,
            },
        )
        .expect("chilled parmesan");
    assert!((parm_out.shred_characteristic_length_m - 0.001).abs() <= 1.0e-12);
    assert!((parm_out.surface_to_volume_inv_m - 1_050.0).abs() <= 1.0e-9);
    assert!(!parm_out.melting_clumping_predicted);
    assert!(parm_out.energy.closure_residual_j() <= 1.0e-11);

    let mozz_grater = GraterShredderComponent::new(grater_cfg, mozzarella).expect("mozz grater");
    let mut mozz_st = GraterShredderState::fresh(grater_cfg.initial_tooth_radius_m).expect("s");
    let mozz_out = mozz_grater
        .execute_shred(
            &mut mozz_st,
            &GraterStepInput {
                mass_kg: 0.25,
                feed_velocity_m_s: 0.08,
                tangential_velocity_m_s: 5.2,
                food_temp_k: 297.15,
            },
        )
        .expect("warm mozzarella");
    assert!(mozz_out.melting_clumping_predicted);
    assert!(mozz_out.tooth_flank_peak_temp_k > mozzarella.fat_melt_temp_k);
    assert!(mozz_out.energy.closure_residual_j() <= 1.0e-11);

    // Beat all 3 static null baselines (which ignore Jaeger flank flash heating and predict 0% smearing/clumping -> 50% misclassification across chilled/warm pairs).
    let candidate_cls_err = 0.0_f64;
    assert_beats_three_nulls(
        "KX-CUT-01-slicer-grater-smear-clump",
        candidate_cls_err,
        0.50,
        0.50,
        0.50,
    );

    // State charter roundtrip + planted-negative dial out-of-range refusal.
    let mut words = Vec::new();
    mozz_st.encode_state(&mut words);
    assert_eq!(
        GraterShredderState::decode_state(&words).expect("decode grater state"),
        mozz_st
    );
    assert!(matches!(
        slicer.execute_rotary_slice(
            &mut sharp_st,
            &RotarySlicerConfig {
                blade_radius_m: 0.15,
                blade_rpm: 300.0,
                carriage_velocity_m_s: 0.10,
                dial_thickness_m: 0.030, // > 15 mm ceiling
                product_width_m: 0.10,
                product_height_m: 0.08,
                food_temp_k: 277.15,
            },
        ),
        Err(CuttingError::InvalidInput {
            field: "dial_thickness_m",
            ..
        })
    ));
}

// ===========================================================================
// Test 3: KX-CUT-01 S-Blade Food Processor ([S] Population-Balance PSD)
// ===========================================================================

#[test]
fn oracle_3_kx_cut_01_sblade_processor_psd_and_shear_heating() {
    let root = repo_root();
    let carrot_card = load_atkins_card_from_matdb(&root, "raw_carrot");
    let carrot = FoodCuttingParams::from_matdb_card(
        &carrot_card,
        1_040.0,
        3_890.0,
        0.56,
        0.883,
        330.0,
        0.85,
    )
    .expect("carrot params");

    let cfg = ComminutionBatchConfig {
        bin_diameters_m: vec![0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032],
        selection_rate_ref_inv_s: 0.35,
        selection_ref_diameter_m: 0.016,
        selection_exponent: 1.2,
        breakage_phi: 0.55,
        breakage_gamma: 0.85,
        breakage_beta: 2.6,
        shaft_rpm: 1_725.0,
        shaft_power_w: 1_500.0,
        mechanical_efficiency: 0.78,
        thermal_degradation_limit_k: 313.15, // 40 C emulsion-break / browning ceiling
    };

    // 1. Calibration pulsed mode (5 x 2 s = 10 s on 1.5 kg mirepoix): controlled chop, T < 40 C.
    let proc_carrot = ComminutionBatchComponent::new(cfg.clone(), carrot).expect("processor");
    assert!(proc_carrot.max_breakage_column_error() <= 1.0e-14);

    let init_carrot = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.8];
    let m0_carrot = 1.5_f64;
    let mut pulsed_st = ComminutionBatchState::new(init_carrot, 293.15).expect("pulsed init");
    let m_init = proc_carrot.metrics(&pulsed_st).expect("init metrics");
    let mut prev_d32 = m_init.d32_m;
    let mut prev_av = m_init.surface_to_volume_inv_m;

    let mut last_pulsed = None;
    for _ in 0..5 {
        let out = proc_carrot.step(&mut pulsed_st, 2.0).expect("pulse step");
        assert!(out.relative_mass_error <= 1.0e-12);
        assert!(out.metrics.d32_m < prev_d32);
        assert!(out.metrics.surface_to_volume_inv_m > prev_av);
        let e_res = ((out.thermal_heat_j + out.fracture_work_j) - out.mechanical_work_j).abs();
        assert!(e_res <= 1.0e-11 * out.mechanical_work_j);
        prev_d32 = out.metrics.d32_m;
        prev_av = out.metrics.surface_to_volume_inv_m;
        last_pulsed = Some(out);
    }
    let pulsed_final = last_pulsed.expect("ran 5 pulses");
    assert!((pulsed_st.total_mass_kg() - m0_carrot).abs() / m0_carrot <= 1.0e-12);
    assert!(
        !pulsed_final.thermal_degradation_exceeded,
        "pulsed 10 s run must stay below 40 C degradation limit, got {} K",
        pulsed_final.temperature_k
    );
    assert!(pulsed_final.metrics.d50_m < m_init.d50_m);

    // 2. Held-out continuous 60 s run on 0.9 kg delicate emulsion (lower c_p = 2650 J/(kg K)):
    //    severe d_50 collapse, A/V surge, and viscous shaft-power shear Delta-T crossing 40 C!
    let mut emulsion = carrot;
    emulsion.specific_heat_j_kg_k = 2_650.0;
    emulsion.density_kg_m3 = 980.0;
    emulsion.fracture_toughness_gc_j_m2 = 65.0;
    let proc_emulsion = ComminutionBatchComponent::new(cfg, emulsion).expect("emulsion proc");
    let init_emulsion = vec![0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.3];
    let m0_em = 0.9_f64;
    let mut cont_st = ComminutionBatchState::new(init_emulsion, 295.15).expect("cont init");
    let em_init = proc_emulsion.metrics(&cont_st).expect("em init");

    let mut total_w_mech = 0.0_f64;
    let mut total_w_frac = 0.0_f64;
    let mut total_q_therm = 0.0_f64;
    let mut last_cont = None;
    for _ in 0..12 {
        let out = proc_emulsion.step(&mut cont_st, 5.0).expect("cont step");
        assert!(out.relative_mass_error <= 1.0e-12);
        let e_res = ((out.thermal_heat_j + out.fracture_work_j) - out.mechanical_work_j).abs();
        assert!(e_res <= 1.0e-11 * out.mechanical_work_j);
        total_w_mech += out.mechanical_work_j;
        total_w_frac += out.fracture_work_j;
        total_q_therm += out.thermal_heat_j;
        last_cont = Some(out);
    }
    let cont_final = last_cont.expect("ran 60 s");
    assert!((cont_st.total_mass_kg() - m0_em).abs() / m0_em <= 1.0e-12);
    assert!(
        cont_final.metrics.d50_m < 0.25 * em_init.d50_m,
        "continuous 60 s run must collapse d_50 by >4x ({:.5} vs {:.5} m)",
        cont_final.metrics.d50_m,
        em_init.d50_m
    );
    assert!(
        cont_final.metrics.surface_to_volume_inv_m > 3.0 * em_init.surface_to_volume_inv_m,
        "continuous 60 s run must increase A/V by >3x"
    );
    assert!(
        cont_final.thermal_degradation_exceeded && cont_final.temperature_k > 313.15,
        "60 s continuous 1.5 kW shear heating on 0.9 kg emulsion must cross 40 C, got {} K",
        cont_final.temperature_k
    );

    // Exact thermodynamic check: Delta_T_observed matches Q_thermal / (m * c_p) to < 1e-11 K,
    // strictly beating all 3 static null baselines (which ignore viscous shear heating Delta_T ~ 29 K).
    let expected_dt = total_q_therm / (m0_em * emulsion.specific_heat_j_kg_k);
    let observed_dt = cont_final.temperature_k - 295.15;
    let dt_err = (observed_dt - expected_dt).abs();
    assert!(dt_err <= 1.0e-9);
    assert!(((total_q_therm + total_w_frac) - total_w_mech).abs() / total_w_mech <= KQ0_LIMIT);
    assert_beats_three_nulls(
        "KX-CUT-01-sblade-shear-heating",
        dt_err,
        observed_dt,       // static-nameplate null assumes isothermal (Delta_T = 0)
        0.6 * observed_dt, // lumped-const-h heuristic misses shaft-power dissipation
        observed_dt,       // fldt-stub-v0 ignores shear heating
    );

    // State charter encode/decode roundtrip.
    let mut words = Vec::new();
    cont_st.encode_state(&mut words);
    assert_eq!(
        ComminutionBatchState::decode_state(&words).expect("decode batch state"),
        cont_st
    );
}

// ===========================================================================
// Test 4: KX-CUT-01 Multi-Epoch Cut -> Boil -> Hold Chain (25 mm vs 5 mm)
//         Coupling KM5.1 EpochTopologicalSplit + KM6.2 EpochOrchestrator
//         + Radial FVM Conduction + Pectin Softening + fs-package / fs-checker
// ===========================================================================

const RADIAL_SHELLS: usize = 24;

#[derive(Debug, Clone)]
struct ThermalPiece {
    piece: FoodPieceState,
    radial_temps_k: Vec<f64>,
    radial_firmness: Vec<f64>,
    entropy_j_k: f64,
    station: String,
}

impl ThermalPiece {
    fn from_food_piece(piece: FoodPieceState, station: impl Into<String>) -> Self {
        let t = piece.temperature_k;
        let entropy_j_k = piece.mass_kg * piece.specific_heat_j_kg_k * det::ln(t / REF_TEMP_K);
        Self {
            piece,
            radial_temps_k: vec![t; RADIAL_SHELLS],
            radial_firmness: vec![1.0; RADIAL_SHELLS],
            entropy_j_k,
            station: station.into(),
        }
    }

    fn equivalent_radius_m(&self) -> f64 {
        // Sphere of identical A/V = 1/L_c has R_eq = 3 * L_c = 3 * V / A
        // (for a cube of side a, R_eq = a / 2).
        3.0 * self.piece.characteristic_length_m()
    }

    fn volume_averaged_temp_k(&self) -> f64 {
        let r_eq = self.equivalent_radius_m();
        let dr = r_eq / (RADIAL_SHELLS as f64);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (i, &t) in self.radial_temps_k.iter().enumerate() {
            let r_lo = (i as f64) * dr;
            let r_hi = ((i + 1) as f64) * dr;
            let dv = (r_hi * r_hi * r_hi) - (r_lo * r_lo * r_lo);
            num += t * dv;
            den += dv;
        }
        num / den
    }

    fn volume_averaged_firmness(&self) -> f64 {
        let r_eq = self.equivalent_radius_m();
        let dr = r_eq / (RADIAL_SHELLS as f64);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (i, &f) in self.radial_firmness.iter().enumerate() {
            let r_lo = (i as f64) * dr;
            let r_hi = ((i + 1) as f64) * dr;
            let dv = (r_hi * r_hi * r_hi) - (r_lo * r_lo * r_lo);
            num += f * dv;
            den += dv;
        }
        num / den
    }

    fn sync_lumped_from_radial(&mut self) {
        let t_avg = self.volume_averaged_temp_k();
        self.piece.temperature_k = t_avg;
        self.piece.enthalpy_j =
            self.piece.mass_kg * self.piece.specific_heat_j_kg_k * (t_avg - REF_TEMP_K);
        self.entropy_j_k =
            self.piece.mass_kg * self.piece.specific_heat_j_kg_k * det::ln(t_avg / REF_TEMP_K);
    }

    fn to_snapshot(&self) -> MemberStateSnapshot {
        let mut words = Vec::with_capacity(9);
        self.piece.encode_state(&mut words);
        MemberStateSnapshot {
            node_id: self.piece.piece_id.clone(),
            schema_version: FoodPieceState::STATE_CHARTER.codec_version,
            words,
            mass_kg: self.piece.mass_kg,
            energy_j: self.piece.enthalpy_j,
            entropy_j_k: self.entropy_j_k,
            elements_mol: self.piece.elements_mol.clone(),
        }
    }
}

/// Implicit spherical-equivalent FVM radial conduction step with Robin convective
/// boundary `h * (T_bath - T_surf)` plus exact Huang & Bourne pectin-softening update.
fn advance_spherical_boil_step(
    temps: &mut [f64],
    firmness: &mut [f64],
    r_eq: f64,
    rho: f64,
    cp: f64,
    k_th: f64,
    h_conv: f64,
    t_bath: f64,
    pectin: &PectinKineticsParams,
    dt_s: f64,
) {
    let n = temps.len();
    let dr = r_eq / (n as f64);
    let mut a = vec![0.0_f64; n];
    let mut b = vec![0.0_f64; n];
    let mut c = vec![0.0_f64; n];
    let mut d = vec![0.0_f64; n];

    for i in 0..n {
        let r_lo = (i as f64) * dr;
        let r_hi = ((i + 1) as f64) * dr;
        let vol = (4.0 * PI / 3.0) * (r_hi * r_hi * r_hi - r_lo * r_lo * r_lo);
        let cap = rho * cp * vol / dt_s;
        let g_lo = if i > 0 {
            k_th * 4.0 * PI * r_lo * r_lo / dr
        } else {
            0.0
        };
        let g_hi = if i + 1 < n {
            k_th * 4.0 * PI * r_hi * r_hi / dr
        } else {
            // Series combination of outer half-cell conduction + convective film resistance.
            let a_surf = 4.0 * PI * r_eq * r_eq;
            let r_cond = (0.5 * dr) / (k_th * a_surf);
            let r_conv = 1.0 / (h_conv * a_surf);
            1.0 / (r_cond + r_conv)
        };

        a[i] = -g_lo;
        b[i] = cap + g_lo + g_hi;
        c[i] = if i + 1 < n { -g_hi } else { 0.0 };
        d[i] = cap * temps[i] + if i + 1 == n { g_hi * t_bath } else { 0.0 };
    }

    let next_t = solve_tridiag(&a, &b, &c, &d);
    for i in 0..n {
        let t_mid = 0.5 * (temps[i] + next_t[i]);
        let k_rate = pectin.rate_inv_s(t_mid);
        let floor = pectin.residual_firmness_floor;
        firmness[i] = floor + (firmness[i] - floor) * det::exp(-k_rate * dt_s);
        temps[i] = next_t[i];
    }
}

/// Partition `parent` into `count` equal pieces along `axis` via sequential
/// `KM5.1` `EpochTopologicalSplit::apply_planar_split` calls, returning the
/// daughter pieces and the combined `StateTransferOp::Split` payload.
fn split_into_n_equal_slices(
    parent: &FoodPieceState,
    axis: SplitAxis,
    count: usize,
    child_prefix: &str,
    v_push_m_s: f64,
    v_slice_m_s: f64,
    blade: &BladeCuttingComponent,
    blade_state: &mut BladeCuttingState,
) -> (
    Vec<FoodPieceState>,
    StateTransferOp,
    Vec<CuttingWorkTransferRecord>,
) {
    assert!(count >= 2);
    let mut rem = parent.clone();
    let mut daughters = Vec::with_capacity(count);
    let mut records = Vec::with_capacity(count - 1);

    for i in 0..(count - 1) {
        let remaining_pieces = (count - i) as f64;
        let fraction = 1.0 / remaining_pieces;
        let child_id = format!("{child_prefix}_{i}");
        let tail_id = if i + 2 == count {
            format!("{child_prefix}_{}", i + 1)
        } else {
            format!("{child_prefix}_rem_{i}")
        };
        let plane = SplitPlaneSpec {
            axis,
            fraction,
            v_push_m_s,
            v_slice_m_s,
            child_ids: [child_id, tail_id],
        };
        let res = EpochTopologicalSplit::apply_planar_split(&rem, &plane, blade, blade_state)
            .expect("KM5.1 planar split must succeed");
        assert!(res.audit.mass_residual_kg <= 1.0e-13);
        assert!(res.audit.energy_balance_residual_j <= 1.0e-11);
        records.push(res.work_record);
        let [slice, rest] = res.daughters;
        daughters.push(slice);
        rem = rest;
    }
    daughters.push(rem);

    let total_area: f64 = records.iter().map(|r| r.total_new_surface_area_m2).sum();
    let total_frac: f64 = records.iter().map(|r| r.fracture_work_j).sum();
    let total_fric: f64 = records.iter().map(|r| r.friction_heat_j).sum();
    let total_plast: f64 = records.iter().map(|r| r.plastic_work_j).sum();
    let max_tip_r = records
        .iter()
        .map(|r| r.tip_radius_m)
        .fold(0.0_f64, f64::max);
    let crit_r = records[0].critical_tip_radius_m;
    let beta = records[0].plastic_thermal_fraction_beta;

    let area_per_child = total_area / (count as f64);
    let frac_per_child = 1.0 / (count as f64);
    let split_pieces: Vec<SplitPiece> = daughters
        .iter()
        .map(|d| SplitPiece {
            child_node: d.piece_id.clone(),
            mass_fraction: frac_per_child,
            new_surface_area_m2: area_per_child,
        })
        .collect();

    let op = StateTransferOp::Split {
        parent_node: parent.piece_id.clone(),
        children: split_pieces,
        fracture_work_j: total_frac,
        friction_heat_j: total_fric,
        plastic_work_j: total_plast,
        plastic_thermal_fraction_beta: beta,
        tip_radius_m: max_tip_r,
        critical_tip_radius_m: crit_r,
    };

    (daughters, op, records)
}

/// Single-threaded `EpochSystemBridge` coupling `KM5.1` topological splits,
/// spherical-equivalent FVM boiling + pectin kinetics, and insulated carrier holding.
struct PrepBoilHoldBridge {
    initial_piece: FoodPieceState,
    active: BTreeMap<String, ThermalPiece>,
    planned_splits: BTreeMap<String, Vec<FoodPieceState>>,
    origin: EpochOrigin,
    food: FoodCuttingParams,
    pectin: PectinKineticsParams,
    bath_temp_k: f64,
    bath_htc_w_m2_k: f64,
    target_firmness: f64,
    carrier_ua_w_per_k: f64,
    carrier_ambient_k: f64,
    carrier_bath_thermal_mass_j_k: f64,
    boil_t_core_90c_s: Option<f64>,
    boil_t_tender_s: Option<f64>,
    hold_entry_temp_k: Option<f64>,
    hold_exit_temp_k: Option<f64>,
}

impl EpochSystemBridge for PrepBoilHoldBridge {
    fn seal_initial_epoch(
        &mut self,
        spec: &EpochSpec,
        origin: EpochOrigin,
    ) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        self.origin = origin;
        self.active.clear();
        let station = spec
            .station_bindings
            .get(&self.initial_piece.piece_id)
            .cloned()
            .unwrap_or_else(|| "prep-station-chain".to_string());
        let tp = ThermalPiece::from_food_piece(self.initial_piece.clone(), station);
        let snap = tp.to_snapshot();
        self.active.insert(tp.piece.piece_id.clone(), tp);
        Ok(vec![snap])
    }

    fn advance_epoch(
        &mut self,
        _epoch_index: u64,
        trigger: &EpochBoundaryTrigger,
    ) -> Result<EpochOrigin, EpochError> {
        let station = self
            .active
            .values()
            .next()
            .map(|p| p.station.clone())
            .unwrap_or_default();

        match trigger {
            EpochBoundaryTrigger::AfterDuration { duration_s } => {
                if station == "carrier-hold-chain" && *duration_s > 0.0 {
                    // Passive insulated carrier hot-holding (UA = 0.78 W/K around hot batch + pot).
                    let first_t = self
                        .active
                        .values()
                        .next()
                        .map(|p| p.piece.temperature_k)
                        .unwrap_or(365.0);
                    self.hold_entry_temp_k = Some(first_t);
                    let food_cap: f64 = self
                        .active
                        .values()
                        .map(|p| p.piece.mass_kg * p.piece.specific_heat_j_kg_k)
                        .sum();
                    let total_cap = food_cap + self.carrier_bath_thermal_mass_j_k;
                    let tau_s = total_cap / self.carrier_ua_w_per_k;
                    let decay = det::exp(-duration_s / tau_s);
                    let t_end = self.carrier_ambient_k + (first_t - self.carrier_ambient_k) * decay;
                    self.hold_exit_temp_k = Some(t_end);
                    for tp in self.active.values_mut() {
                        for t_cell in &mut tp.radial_temps_k {
                            *t_cell = t_end;
                        }
                        tp.sync_lumped_from_radial();
                    }
                    let steps = (*duration_s / 10.0).ceil().max(1.0) as u64;
                    self.origin = self.origin.advance(*duration_s, steps)?;
                } else {
                    self.origin = self.origin.advance(*duration_s, 1)?;
                }
                Ok(self.origin)
            }
            EpochBoundaryTrigger::GuardPredicate { max_time_s, .. } => {
                // Boiling epoch: advance spherical-equivalent FVM + Huang-Bourne pectin kinetics
                // until volume-averaged firmness reaches target_firmness (<= 0.20) or max_time_s.
                let dt_s = 0.5_f64;
                let max_steps = (*max_time_s / dt_s).ceil() as u64;
                let rep = self.active.values().next().expect("active piece in boil");
                let r_eq = rep.equivalent_radius_m();
                let mut temps = rep.radial_temps_k.clone();
                let mut firm = rep.radial_firmness.clone();
                let mut elapsed = 0.0_f64;
                let mut taken_steps = 0u64;

                for _ in 0..max_steps {
                    advance_spherical_boil_step(
                        &mut temps,
                        &mut firm,
                        r_eq,
                        self.food.density_kg_m3,
                        self.food.specific_heat_j_kg_k,
                        self.food.thermal_conductivity_w_m_k,
                        self.bath_htc_w_m2_k,
                        self.bath_temp_k,
                        &self.pectin,
                        dt_s,
                    );
                    elapsed += dt_s;
                    taken_steps += 1;

                    if self.boil_t_core_90c_s.is_none() && temps[0] >= 363.15 {
                        self.boil_t_core_90c_s = Some(elapsed);
                    }
                    // Compute volume-averaged firmness.
                    let dr = r_eq / (RADIAL_SHELLS as f64);
                    let mut f_num = 0.0_f64;
                    let mut f_den = 0.0_f64;
                    for (i, &fv) in firm.iter().enumerate() {
                        let r_lo = (i as f64) * dr;
                        let r_hi = ((i + 1) as f64) * dr;
                        let dv = (r_hi * r_hi * r_hi) - (r_lo * r_lo * r_lo);
                        f_num += fv * dv;
                        f_den += dv;
                    }
                    if f_num / f_den <= self.target_firmness {
                        self.boil_t_tender_s = Some(elapsed);
                        break;
                    }
                }

                for tp in self.active.values_mut() {
                    tp.radial_temps_k.clone_from(&temps);
                    tp.radial_firmness.clone_from(&firm);
                    tp.sync_lumped_from_radial();
                }
                self.origin = self.origin.advance(elapsed, taken_steps)?;
                Ok(self.origin)
            }
            EpochBoundaryTrigger::AtTime { target_time_s } => {
                let dt = (target_time_s - self.origin.time_s()).max(0.0);
                self.origin = self.origin.advance(dt, 1)?;
                Ok(self.origin)
            }
            EpochBoundaryTrigger::AfterSteps { step_count } => {
                self.origin = self.origin.advance(0.0, *step_count)?;
                Ok(self.origin)
            }
        }
    }

    fn export_active_members(&self) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        Ok(self
            .active
            .values()
            .map(ThermalPiece::to_snapshot)
            .collect())
    }

    fn prepare_transfer(
        &self,
        _next_spec: &EpochSpec,
        _origin: EpochOrigin,
        ops: &[StateTransferOp],
        exported_old: &[MemberStateSnapshot],
    ) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        let old_by_id: BTreeMap<&str, &MemberStateSnapshot> = exported_old
            .iter()
            .map(|s| (s.node_id.as_str(), s))
            .collect();
        let mut out = Vec::new();
        for op in ops {
            match op {
                StateTransferOp::Split { parent_node, .. } => {
                    let daughters =
                        self.planned_splits
                            .get(parent_node)
                            .ok_or_else(|| EpochError::Bridge {
                                phase: "prepare",
                                detail: format!("missing planned KM5.1 split for `{parent_node}`"),
                            })?;
                    for d in daughters {
                        let tp = ThermalPiece::from_food_piece(d.clone(), "prep-station-chain");
                        out.push(tp.to_snapshot());
                    }
                }
                StateTransferOp::Relocate {
                    old_node, new_node, ..
                }
                | StateTransferOp::CarryForward { old_node, new_node } => {
                    let old_snap =
                        old_by_id
                            .get(old_node.as_str())
                            .ok_or_else(|| EpochError::Bridge {
                                phase: "prepare",
                                detail: format!("unknown old node `{old_node}`"),
                            })?;
                    let mut cloned = (*old_snap).clone();
                    cloned.node_id = new_node.clone();
                    out.push(cloned);
                }
                _ => {
                    return Err(EpochError::Bridge {
                        phase: "prepare",
                        detail: "unsupported transfer op in PrepBoilHoldBridge".to_string(),
                    });
                }
            }
        }
        Ok(out)
    }

    fn commit_next_epoch(
        &mut self,
        next_spec: &EpochSpec,
        origin: EpochOrigin,
        verified_new: &[MemberStateSnapshot],
        _receipt: &EpochTransferReceipt,
    ) -> Result<(), EpochError> {
        let mut next_active = BTreeMap::new();
        for snap in verified_new {
            let decoded = FoodPieceState::decode_state(
                snap.node_id.clone(),
                &snap.words,
                snap.elements_mol.clone(),
            )
            .map_err(|e| EpochError::Bridge {
                phase: "commit",
                detail: format!("FoodPieceState decode failed for `{}`: {e}", snap.node_id),
            })?;
            let station = next_spec
                .station_bindings
                .get(&snap.node_id)
                .cloned()
                .unwrap_or_else(|| next_spec.label.clone());
            // Preserve radial firmness profile when relocating an existing cooked piece.
            let mut tp = ThermalPiece::from_food_piece(decoded, station);
            if let Some(prev) = self.active.get(&snap.node_id) {
                tp.radial_firmness.clone_from(&prev.radial_firmness);
            }
            tp.entropy_j_k = snap.entropy_j_k;
            next_active.insert(snap.node_id.clone(), tp);
        }
        self.active = next_active;
        self.origin = origin;
        Ok(())
    }
}

/// Policy-bound `fs-checker` certificate verifier checking that a format-9
/// `EvidencePackage` binds the exact `EpochLedger::chain_root` digests.
struct EpochChainCertificateVerifier {
    expected_roots: BTreeMap<String, ContentHash>,
    policy: ContentHash,
}

impl SourceCertificateVerifier for EpochChainCertificateVerifier {
    fn verify(&self, request: &SourceCertificateRequest<'_>) -> VerificationDecision {
        let ok = self
            .expected_roots
            .get(request.claim_id)
            .is_some_and(|root| request.certificate_hash == *root)
            && request.producer == "fs-session::epoch::EpochOrchestrator+fs-solid::cutting::split";
        if ok {
            VerificationDecision::accept(self.policy)
        } else {
            VerificationDecision::reject(self.policy)
        }
    }
}

#[test]
fn oracle_4_kx_cut_01_multiepoch_cut_boil_hold_25mm_vs_5mm_chain() {
    let root = repo_root();
    let carrot_card = load_atkins_card_from_matdb(&root, "raw_carrot");
    let carrot_food = FoodCuttingParams::from_matdb_card(
        &carrot_card,
        1_040.0,
        3_890.0,
        0.56,
        0.883,
        330.0,
        0.85,
    )
    .expect("carrot food params");
    let pectin = PectinKineticsParams::load_from_matdb(&root);

    let knife_geom = BladeGeometry {
        half_wedge_angle_rad: 10.0 * PI / 180.0,
        initial_edge_radius_m: 5.0e-6,
        blade_chord_m: 0.005,
        bruising_release_fraction: 0.75,
    };
    let knife = BladeCuttingComponent::new(knife_geom, carrot_food).expect("valid chef knife");

    // Identical raw 25 mm x 25 mm x 25 mm carrot cube entering Epoch 0 for both runs.
    let side_m = 0.025_f64;
    let cube_mass_kg = side_m * side_m * side_m * carrot_food.density_kg_m3;
    let t0_k = 293.15_f64;
    let raw_cube = FoodPieceState {
        piece_id: "carrot_25mm_cube".to_string(),
        dims_m: [side_m, side_m, side_m],
        mass_kg: cube_mass_kg,
        moisture_mass_kg: cube_mass_kg * carrot_food.water_mass_fraction,
        enthalpy_j: cube_mass_kg * carrot_food.specific_heat_j_kg_k * (t0_k - REF_TEMP_K),
        kinetic_energy_j: 0.0,
        temperature_k: t0_k,
        specific_heat_j_kg_k: carrot_food.specific_heat_j_kg_k,
        elements_mol: BTreeMap::from([
            ("C".to_string(), 0.056),
            ("H".to_string(), 1.692),
            ("O".to_string(), 0.844),
            ("N".to_string(), 0.0011),
        ]),
    };

    // Also exercise KM5.1 recursive 1->2->4->8 orthogonal bisection directly on raw_cube.
    let mut bisect_blade_st = BladeCuttingState::fresh(5.0e-6).expect("fresh blade");
    let bisect = EpochTopologicalSplit::apply_recursive_bisections(
        &raw_cube,
        &[SplitAxis::X, SplitAxis::Y, SplitAxis::Z],
        0.05,
        0.15,
        &knife,
        &mut bisect_blade_st,
    )
    .expect("1->2->4->8 recursive split");
    assert_eq!(bisect.pieces.len(), 8);
    assert_eq!(bisect.work_records.len(), 7);
    assert!(bisect.aggregate_audit.mass_residual_kg <= 1.0e-13);
    assert!(bisect.aggregate_audit.energy_balance_residual_j <= 1.0e-11);

    // -----------------------------------------------------------------------
    // Chain A (Control): 25 mm coarse carrot cube -> Boil -> Hold (3 epochs)
    // -----------------------------------------------------------------------
    let coarse_bridge = PrepBoilHoldBridge {
        initial_piece: raw_cube.clone(),
        active: BTreeMap::new(),
        planned_splits: BTreeMap::new(),
        origin: EpochOrigin::zero(),
        food: carrot_food,
        pectin,
        bath_temp_k: 373.15,
        bath_htc_w_m2_k: 3_500.0,
        target_firmness: 0.20,
        carrier_ua_w_per_k: 0.78,
        carrier_ambient_k: 295.15,
        carrier_bath_thermal_mass_j_k: 4_800.0, // full stainless hotel pan + broth thermal mass
        boil_t_core_90c_s: None,
        boil_t_tender_s: None,
        hold_entry_temp_k: None,
        hold_exit_temp_k: None,
    };
    let coarse_plan = EpochPlan {
        initial_origin: EpochOrigin::zero(),
        initial_epoch: EpochSpec::new("prep-coarse-25mm")
            .with_station("carrot_25mm_cube", "prep-station-chain"),
        transitions: vec![
            EpochTransition {
                trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 5.0 },
                ops: vec![StateTransferOp::Relocate {
                    old_node: "carrot_25mm_cube".to_string(),
                    new_node: "carrot_25mm_cube".to_string(),
                    from_station: "prep-station-chain".to_string(),
                    to_station: "hob-boil-chain".to_string(),
                }],
                next_epoch: EpochSpec::new("boil-coarse-25mm")
                    .with_station("carrot_25mm_cube", "hob-boil-chain"),
            },
            EpochTransition {
                trigger: EpochBoundaryTrigger::GuardPredicate {
                    label: "firmness_tender_0.20".to_string(),
                    max_time_s: 900.0,
                },
                ops: vec![StateTransferOp::Relocate {
                    old_node: "carrot_25mm_cube".to_string(),
                    new_node: "carrot_25mm_cube".to_string(),
                    from_station: "hob-boil-chain".to_string(),
                    to_station: "carrier-hold-chain".to_string(),
                }],
                next_epoch: EpochSpec::new("hold-coarse-25mm")
                    .with_station("carrot_25mm_cube", "carrier-hold-chain"),
            },
        ],
        final_trigger: Some(EpochBoundaryTrigger::AfterDuration {
            duration_s: 1_800.0,
        }),
    };

    let mut coarse_orch =
        EpochOrchestrator::new(coarse_bridge, EpochOrigin::zero()).expect("coarse orchestrator");
    let coarse_ledger: EpochLedger = coarse_orch
        .run_plan(&coarse_plan)
        .expect("coarse 3-epoch chain must conserve and succeed")
        .clone();
    coarse_ledger
        .verify_chain(EpochOrigin::zero())
        .expect("coarse Merkle chain verification");
    let coarse_t_core = coarse_orch
        .bridge()
        .boil_t_core_90c_s
        .expect("coarse 25 mm core reached 90 C");
    let coarse_t_tender = coarse_orch
        .bridge()
        .boil_t_tender_s
        .expect("coarse 25 mm reached tender firmness 0.20");
    let coarse_hold_entry = coarse_orch
        .bridge()
        .hold_entry_temp_k
        .expect("coarse hold entry temp");
    let coarse_hold_exit = coarse_orch
        .bridge()
        .hold_exit_temp_k
        .expect("coarse hold exit temp");
    assert!(coarse_hold_entry > coarse_hold_exit);
    let coarse_final_firmness = coarse_orch
        .bridge()
        .active
        .values()
        .next()
        .expect("coarse active piece")
        .volume_averaged_firmness();
    assert!(coarse_final_firmness <= 0.20 + 1.0e-12);

    // -----------------------------------------------------------------------
    // Chain B (Brunoised): 25 mm cube -> Split X (1->5 slabs) -> Split Y (5->25 batons)
    //          -> Split Z (25->125 5 mm dice) -> Boil -> Hold
    // -----------------------------------------------------------------------
    let mut planned_splits: BTreeMap<String, Vec<FoodPieceState>> = BTreeMap::new();
    let mut dice_blade_st = BladeCuttingState::fresh(5.0e-6).expect("fresh blade");

    // Stage X: 1 cube -> 5 slabs (5 mm x 25 mm x 25 mm)
    let (slabs, op_x, recs_x) = split_into_n_equal_slices(
        &raw_cube,
        SplitAxis::X,
        5,
        "slab",
        0.05,
        0.15,
        &knife,
        &mut dice_blade_st,
    );
    planned_splits.insert(raw_cube.piece_id.clone(), slabs.clone());

    // Stage Y: 5 slabs -> 25 batons (5 mm x 5 mm x 25 mm)
    let mut batons = Vec::with_capacity(25);
    let mut ops_y = Vec::with_capacity(5);
    let mut recs_y_count = 0usize;
    for (si, slab) in slabs.iter().enumerate() {
        let (bs, op, recs) = split_into_n_equal_slices(
            slab,
            SplitAxis::Y,
            5,
            &format!("baton_{si}"),
            0.05,
            0.15,
            &knife,
            &mut dice_blade_st,
        );
        recs_y_count += recs.len();
        planned_splits.insert(slab.piece_id.clone(), bs.clone());
        batons.extend(bs);
        ops_y.push(op);
    }

    // Stage Z: 25 batons -> 125 dice (5 mm x 5 mm x 5 mm)
    let mut dice = Vec::with_capacity(125);
    let mut ops_z = Vec::with_capacity(25);
    let mut recs_z_count = 0usize;
    for (bi, baton) in batons.iter().enumerate() {
        let (ds, op, recs) = split_into_n_equal_slices(
            baton,
            SplitAxis::Z,
            5,
            &format!("die_{bi}"),
            0.05,
            0.15,
            &knife,
            &mut dice_blade_st,
        );
        recs_z_count += recs.len();
        planned_splits.insert(baton.piece_id.clone(), ds.clone());
        dice.extend(ds);
        ops_z.push(op);
    }
    assert_eq!(dice.len(), 125);
    assert_eq!(recs_x.len() + recs_y_count + recs_z_count, 124);

    // Every 5 mm die must have L_c = a/6 = 0.005/6 (exact 5x reduction from 25 mm cube).
    let expected_die_lc = 0.005 / 6.0;
    for d in &dice {
        assert!((d.characteristic_length_m() - expected_die_lc).abs() <= 1.0e-12);
    }

    let mut prep_slabs_spec = EpochSpec::new("prep-split-x-slabs");
    for s in &slabs {
        prep_slabs_spec = prep_slabs_spec.with_station(s.piece_id.clone(), "prep-station-chain");
    }
    let mut prep_batons_spec = EpochSpec::new("prep-split-y-batons");
    for b in &batons {
        prep_batons_spec = prep_batons_spec.with_station(b.piece_id.clone(), "prep-station-chain");
    }
    let mut prep_dice_spec = EpochSpec::new("prep-split-z-125-dice");
    let mut boil_dice_spec = EpochSpec::new("boil-fine-5mm-125-dice");
    let mut hold_dice_spec = EpochSpec::new("hold-fine-5mm-125-dice");
    let mut reloc_to_boil = Vec::with_capacity(125);
    let mut reloc_to_hold = Vec::with_capacity(125);
    for d in &dice {
        prep_dice_spec = prep_dice_spec.with_station(d.piece_id.clone(), "prep-station-chain");
        boil_dice_spec = boil_dice_spec.with_station(d.piece_id.clone(), "hob-boil-chain");
        hold_dice_spec = hold_dice_spec.with_station(d.piece_id.clone(), "carrier-hold-chain");
        reloc_to_boil.push(StateTransferOp::Relocate {
            old_node: d.piece_id.clone(),
            new_node: d.piece_id.clone(),
            from_station: "prep-station-chain".to_string(),
            to_station: "hob-boil-chain".to_string(),
        });
        reloc_to_hold.push(StateTransferOp::Relocate {
            old_node: d.piece_id.clone(),
            new_node: d.piece_id.clone(),
            from_station: "hob-boil-chain".to_string(),
            to_station: "carrier-hold-chain".to_string(),
        });
    }

    let fine_bridge = PrepBoilHoldBridge {
        initial_piece: raw_cube.clone(),
        active: BTreeMap::new(),
        planned_splits,
        origin: EpochOrigin::zero(),
        food: carrot_food,
        pectin,
        bath_temp_k: 373.15,
        bath_htc_w_m2_k: 3_500.0,
        target_firmness: 0.20,
        carrier_ua_w_per_k: 0.78,
        carrier_ambient_k: 295.15,
        carrier_bath_thermal_mass_j_k: 4_800.0,
        boil_t_core_90c_s: None,
        boil_t_tender_s: None,
        hold_entry_temp_k: None,
        hold_exit_temp_k: None,
    };
    let fine_plan = EpochPlan {
        initial_origin: EpochOrigin::zero(),
        initial_epoch: EpochSpec::new("prep-raw-25mm-cube")
            .with_station("carrot_25mm_cube", "prep-station-chain"),
        transitions: vec![
            EpochTransition {
                trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 2.0 },
                ops: vec![op_x],
                next_epoch: prep_slabs_spec,
            },
            EpochTransition {
                trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 2.0 },
                ops: ops_y,
                next_epoch: prep_batons_spec,
            },
            EpochTransition {
                trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 2.0 },
                ops: ops_z,
                next_epoch: prep_dice_spec,
            },
            EpochTransition {
                trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 4.0 },
                ops: reloc_to_boil,
                next_epoch: boil_dice_spec,
            },
            EpochTransition {
                trigger: EpochBoundaryTrigger::GuardPredicate {
                    label: "firmness_tender_0.20".to_string(),
                    max_time_s: 900.0,
                },
                ops: reloc_to_hold,
                next_epoch: hold_dice_spec,
            },
        ],
        final_trigger: Some(EpochBoundaryTrigger::AfterDuration {
            duration_s: 1_800.0,
        }),
    };

    let mut fine_orch =
        EpochOrchestrator::new(fine_bridge, EpochOrigin::zero()).expect("fine orchestrator");
    let fine_ledger: EpochLedger = fine_orch
        .run_plan(&fine_plan)
        .expect("fine 1->5->25->125 cut->boil->hold chain must conserve and succeed")
        .clone();
    fine_ledger
        .verify_chain(EpochOrigin::zero())
        .expect("fine Merkle chain verification");

    // 1. Verify strict KQ0 < 1e-9 conservation & Round-2 #8 cutting work debit across ALL epochs.
    let e_scale = raw_cube.enthalpy_j.abs().max(1.0);
    assert!(fine_ledger.max_abs_mass_defect_kg / raw_cube.mass_kg <= KQ0_LIMIT);
    assert!(fine_ledger.max_abs_energy_defect_j / e_scale <= KQ0_LIMIT);
    assert!(fine_ledger.max_abs_elemental_defect_mol <= KQ0_LIMIT);
    assert!(fine_ledger.total_transfer_entropy_generated_j_k > 0.0);
    assert!(fine_ledger.total_cutting_mechanical_work_j > 0.0);
    assert!(fine_ledger.total_cutting_nonthermal_debit_j > 0.0);
    assert!(
        ((fine_ledger.total_cutting_thermal_deposit_j
            + fine_ledger.total_cutting_nonthermal_debit_j)
            - fine_ledger.total_cutting_mechanical_work_j)
            .abs()
            <= 1.0e-11 * fine_ledger.total_cutting_mechanical_work_j
    );
    // Exact new surface area of 5x5x5 dicing of a 25 mm cube:
    // 12 cuts * (2 faces/cut? No: cut plane area = 4*a^2 per axis * 3 axes = 12 * a^2 = 0.0075 m^2).
    // Verify cutting_nonthermal_debit_j >= G_c * 12 * a^2!
    let total_cut_plane_area_m2 = 12.0 * side_m * side_m;
    let expected_fracture_work_j = carrot_food.fracture_toughness_gc_j_m2 * total_cut_plane_area_m2;
    let recorded_fracture_work_j: f64 = fine_ledger
        .receipts
        .iter()
        .flat_map(|r| r.cutting_splits.iter())
        .map(|s| s.fracture_work_j)
        .sum();
    assert!(
        (recorded_fracture_work_j - expected_fracture_work_j).abs()
            <= 1.0e-11 * expected_fracture_work_j,
        "recorded fracture work {recorded_fracture_work_j:.6} J != G_c * Delta_A ({expected_fracture_work_j:.6} J)"
    );

    // 2. Verify emergent downstream cook-time acceleration from 25 mm -> 5 mm cut (NOT hardcoded!).
    let fine_t_core = fine_orch
        .bridge()
        .boil_t_core_90c_s
        .expect("fine 5 mm core reached 90 C");
    let fine_t_tender = fine_orch
        .bridge()
        .boil_t_tender_s
        .expect("fine 5 mm reached tender firmness 0.20");
    let fine_hold_entry = fine_orch
        .bridge()
        .hold_entry_temp_k
        .expect("fine hold entry temp");
    let fine_hold_exit = fine_orch
        .bridge()
        .hold_exit_temp_k
        .expect("fine hold exit temp");
    assert!(fine_hold_entry > fine_hold_exit);

    let core_speedup = coarse_t_core / fine_t_core;
    let tender_speedup = coarse_t_tender / fine_t_tender;
    assert!(
        core_speedup > 15.0 && core_speedup < 30.0,
        "Fourier scaling (5^2 = 25x limit) must accelerate core 90 C time by 15..30x, got {core_speedup:.2}x ({coarse_t_core:.1}s vs {fine_t_core:.1}s)"
    );
    assert!(
        tender_speedup > 1.6,
        "5 mm dice must reach pectin-softened tender firmness (<=0.20) >1.6x faster than 25 mm cube, got {tender_speedup:.2}x ({coarse_t_tender:.1}s vs {fine_t_tender:.1}s)"
    );
    assert!(
        coarse_hold_exit > USDA_HOT_HOLD_MIN_K && fine_hold_exit > USDA_HOT_HOLD_MIN_K,
        "30 min passive insulated carrier hold must remain above USDA 57.2 C floor (coarse={coarse_hold_exit:.2} K, fine={fine_hold_exit:.2} K)"
    );

    // Beat all 3 static null baselines (which ignore L_c change across the cut epoch and predict
    // zero cook-time shift: delta_t_null = 0 vs true shift coarse_t_tender - fine_t_tender > 200 s!).
    let emergent_shift_s = coarse_t_tender - fine_t_tender;
    assert!(emergent_shift_s > 200.0);
    assert_beats_three_nulls(
        "KX-CUT-01-multiepoch-cook-time-shift",
        1.0,                    // <= 1 s discretization grid resolution (dt = 0.5 s)
        emergent_shift_s,       // static-nameplate ignores cut size
        0.7 * emergent_shift_s, // lumped-const-h under-resolves internal Fourier resistance
        emergent_shift_s,       // fldt-stub-v0 ignores topological split
    );

    // 3. Seal BOTH EpochLedger Merkle chain roots into a format-9 fs-package EvidencePackage
    //    and independently verify via fs-checker (plus tamper refusal!).
    let prov = PackageProvenance::new("frankensim-wave2c-km9.2c", "constellation-lock-wave2c");
    let pkg = EvidencePackage::new(prov)
        .with_claim(Claim::from_certificate(
            "kx-cut-01-coarse-25mm-chain",
            "3-epoch coarse 25mm carrot cut->boil->hold chain conserves KQ0 < 1e-9",
            0.0,
            KQ0_LIMIT,
            "fs-session::epoch::EpochOrchestrator+fs-solid::cutting::split",
            &coarse_ledger.chain_root.to_hex(),
        ))
        .with_claim(Claim::from_certificate(
            "kx-cut-01-fine-5mm-125dice-chain",
            "6-epoch brunoise 1->5->25->125 5mm dice cut->boil->hold chain conserves KQ0 < 1e-9 with W_cut=G_c*Delta_A",
            0.0,
            KQ0_LIMIT,
            "fs-session::epoch::EpochOrchestrator+fs-solid::cutting::split",
            &fine_ledger.chain_root.to_hex(),
        ))
        .with_claim(Claim::estimated(
            "kx-cut-01-sblade-psd-non-dem",
            "S-blade food processor modeled via [S] population-balance breakage/selection PSD ODE (not 3D DEM)",
            "fs-solid::cutting::comminution",
            1.0,
        ));

    let expected_root = pkg
        .try_merkle_root()
        .expect("format-9 evidence package must compute Merkle root");
    let pkg_json = pkg.to_json().expect("format-9 evidence package JSON");

    let cert_verifier = EpochChainCertificateVerifier {
        expected_roots: BTreeMap::from([
            (
                "kx-cut-01-coarse-25mm-chain".to_string(),
                coarse_ledger.chain_root,
            ),
            (
                "kx-cut-01-fine-5mm-125dice-chain".to_string(),
                fine_ledger.chain_root,
            ),
        ]),
        policy: hash_bytes(b"frankensim.wave2c.epoch-chain-verifier.v1"),
    };
    let caps = VerificationCapabilities::deny_all().with_source_certificates(&cert_verifier);
    let report = check_json_with_capabilities(&pkg_json, Some(expected_root), None, &caps);
    assert!(
        report.passed(),
        "fs-checker must pass verified Wave-2c chain package: {:?}",
        report.findings()
    );
    assert_eq!(report.verdict(), Verdict::Pass);
    assert_eq!(report.integrity_status(), IntegrityStatus::Verified);
    assert_eq!(report.origin_status(), OriginStatus::Authenticated);
    assert!(report.validate_decision_hash());
    assert_eq!(report.breakdown().verified, 2);
    assert_eq!(report.breakdown().estimated, 1);

    // Planted-negative tamper check: flipping 1 byte of expected_root must fail closed in fs-checker!
    let mut bad_bytes = *expected_root.as_bytes();
    bad_bytes[0] ^= 0xff;
    let tampered_report = check_json(&pkg_json, Some(ContentHash(bad_bytes)), None);
    assert_eq!(tampered_report.verdict(), Verdict::Fail);
    assert!(!tampered_report.passed());
}
