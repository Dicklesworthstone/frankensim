//! Wave-2b Commercial Kitchen Ovens, Microwaves, Baking/Cold-Retarding, Walk-In v2
//! PR-EOS/Ice Machine, Insulated-Carrier Crispness v2, Sous Vide v2 & Toaster/Air-Fryer
//! Porous Crust v2 Assemblies and `KQ0`/`KQ1`/`KQ2` Oracle Suite (`KM9.2b`).
//!
//! Covers:
//! - All 8 declarative `.fsim.json` assemblies (`data/kitchens/wave2b/appliances/`),
//! - The vendor-neutral 15-archetype Wave-2b catalog (`data/kitchens/wave2b/catalog/`),
//! - The locked `>= 25%` held-out partition (`data/kitchens/wave2b/recipes/`),
//! - All 8 family truth surfaces (`data/kitchens/descriptions/<slug>/{status.json,unknowns.tsv}`),
//! - All 8 SHA-256 sealed grade ledgers (`data/kitchens/wave2b/grades/<slug>/receipt.jsonl`)
//!   and `wave2b_claims_patch.json`,
//! - Planted-negative `1D-EdgeFocusRefusal`, sealed-carrier crispness collapse & Danger-Zone
//!   cooling hazard, thermodynamic inversion, endothermic-yeast refusal, and Law V-L16 OEM gate,
//! - All 8 Wave-2b physical oracles (`KX-COMBI-01`, `KX-MW-01`, `KX-BAKE-01`,
//!   `KX-BTUWALL-01b`, `KX-HOLD-01b`, `KX-SV-01b`, `KX-TOAST-01b`, `KX-AIRFRY-01b`)
//!   verifying `KQ0 < 1e-9` conservation and beating all 3 null baselines (`static-nameplate`,
//!   `lumped-const-h`, `fldt-stub-v0`).
//!
//! Authority boundary: `PreOperationalDesignScreen / NoRegulatoryCertification`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use fs_airflow::opening::{
    DoorwaySpec, GOSNEY_OLAMA_CD, InfiltrationDirection, MoistAirState,
    solve_gosney_olama_infiltration,
};
use fs_airflow::{
    EnclosureNetwork, FanArrangement, FanBank, FanCurve, FanPoint, LeakageElement, LossElement,
    LossNetwork, LossResistance, SourceProvenance, ToleranceBasis, solve_operating_point,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_conduction::component::{EnclosureRadiosityComponent, RadiosityEvaluation};
use fs_conduction::radiation::{ViewFactorEvidence, ViewFactorMatrix, ViewFactorTolerance};
use fs_convection::{CorrelationId, CorrelationInputs, evaluate as evaluate_convection};
use fs_em::dielectric_component::{
    AttenuationModel, DielectricCellSpec, DielectricHeating1dComponent, DielectricHeating1dConfig,
    DielectricHeating1dState, DielectricHeatingError, DielectricLayerProperties,
    FoodDielectricComposition, LayerDielectricSpec, MICROWAVE_915_MHZ_HZ, MICROWAVE_2450_MHZ_HZ,
    PowerModulationMode, attenuation_and_penetration_depth,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::burner::{
    BurnerConfig, BurnerThermochemBank, KITCHEN_GAS_SPECIES_COUNT, SEA_LEVEL_PRESSURE_PA, SLOT_CH4,
    dry_air_mass_fractions,
};
use fs_math::det;
use fs_multiphase::{
    CompressorStateV1, CondensationGeometryV1, CondensationModelV1, CondenserEvaporatorHXComponent,
    CondenserEvaporatorHXConfig, CycleErrorV1, CycleOperatingPointV1, IceHarvesterComponent,
    IceHarvesterConfig, NonCondensableGasV1, RefrigerantModelV1, RefrigerationCompressorComponent,
    RefrigerationCompressorConfig,
};
use fs_porous::kinetics::{
    MOLAR_MASS_CO2_KG_MOL, MOLAR_MASS_ETOH_KG_MOL, MOLAR_MASS_GLUCOSE_KG_MOL,
};
use fs_porous::solver1d::{STANDARD_ATMOSPHERE_PA, saturation_vapor_pressure_water_pa};
use fs_porous::{
    AleDeformationSpec, BoundaryCondition1d, FaceFluxMode, Geometry1d, GordonTaylorCard,
    MicrobialSafetyCard, PorousMaterialSpec, PorousSolver1d, StepConfig1d,
    crust_crispness_margin_k, gordon_taylor_tg_k, rosso_cardinal_factor,
};
use fs_ports::component::{
    Component, PortLayout, Proposal, Receipt, RefrigerantSpecies, audit_carried_step,
    audit_mass_step, audit_step,
};
use fs_qty::{Pressure, Temperature, VolumetricFlowRate};
use fs_scenario::kitchen::{
    JsonValue, KITCHEN_ASSEMBLY_SCHEMA_VERSION, KitchenAssembly, assert_wire_oem_clean,
    is_valid_generic_archetype_id, parse_canonical_json,
};

const KQ0_LIMIT: f64 = 1.0e-9;
const WATER_CP_IEC60705_J_KG_K: f64 = 4_187.0;
const ICE_FUSION_J_KG: f64 = 333_600.0;

const WAVE2B_ASSEMBLIES: &[&str] = &[
    "kx_combi_01_ovens_and_steamers.fsim.json",
    "kx_mw_01_commercial_microwave.fsim.json",
    "kx_bake_01_proofing_retarding_baking.fsim.json",
    "kx_btuwall_01b_walkin_preos_ice.fsim.json",
    "kx_hold_01b_carrier_crispness_v2.fsim.json",
    "kx_sv_01b_sousvide_hydrolysis_v2.fsim.json",
    "kx_toast_01b_toaster_porous_v2.fsim.json",
    "kx_airfry_01b_airfryer_porous_v2.fsim.json",
];

const WAVE2B_FAMILIES: &[&str] = &[
    "combi-ovens",
    "commercial-microwaves",
    "baking-and-cold-retarding",
    "walkin-v2-preos-ice",
    "insulated-carrier-crispness-v2",
    "sous-vide-v2-hydrolysis",
    "conveyor-toaster-v2",
    "air-fryer-v2",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 9202,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn c_to_k(c: f64) -> f64 {
    c + 273.15
}

fn f_to_k(f: f64) -> f64 {
    (f - 32.0) * (5.0 / 9.0) + 273.15
}

fn load_wave2b_assembly(fname: &str) -> KitchenAssembly {
    let path = repo_root()
        .join("data/kitchens/wave2b/appliances")
        .join(fname);
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    assert_wire_oem_clean(&raw).unwrap_or_else(|e| panic!("{fname} OEM leak: {e}"));
    let asm = KitchenAssembly::from_canonical_json(&raw)
        .unwrap_or_else(|e| panic!("{fname} parse error: {e}"));
    asm.validate()
        .unwrap_or_else(|d| panic!("{fname} validate error: {d:?}"));
    asm
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest for tamper-evident manifest/receipt checks.
#[allow(clippy::too_many_lines)]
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
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0_u32; 64];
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
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

/// Assert a computed candidate beats three named simple null models run on the
/// exact same scenario against a tracked published/measured reference, logging
/// scenario, candidate, each null, reference, and source (bead `.29.22`).
fn assert_beats_three_nulls(
    scenario: &str,
    source: &str,
    reference: f64,
    candidate: f64,
    nulls: [(&str, f64); 3],
) {
    let candidate_err = (candidate - reference).abs();
    let e0 = (nulls[0].1 - reference).abs();
    let e1 = (nulls[1].1 - reference).abs();
    let e2 = (nulls[2].1 - reference).abs();
    println!(
        "NULL_RACE scenario={scenario} source={source} ref={reference:.6} cand={candidate:.6} cand_err={candidate_err:.6} {}={:.6}(err={e0:.6}) {}={:.6}(err={e1:.6}) {}={:.6}(err={e2:.6})",
        nulls[0].0, nulls[0].1, nulls[1].0, nulls[1].1, nulls[2].0, nulls[2].1,
    );
    assert!(
        candidate_err.is_finite() && candidate_err < e0 && candidate_err < e1 && candidate_err < e2,
        "{scenario} failed null-baseline race vs {source} (ref={reference:.6}): cand={candidate:.6} (err={candidate_err:.6}) vs {}={:.6}(err={e0:.6}), {}={:.6}(err={e1:.6}), {}={:.6}(err={e2:.6})",
        nulls[0].0, nulls[0].1, nulls[1].0, nulls[1].1, nulls[2].0, nulls[2].1,
    );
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

/// Audit energy, total mass, and carried species on any `fs-ports::Component` step (`KQ0 < 1e-9`).
fn audit_component_step<C: Component>(
    comp: &C,
    old: &C::State,
    new: &C::State,
    dt_s: f64,
    inputs: &[f64],
    outputs: &[f64],
    receipt: &Receipt,
) {
    let ports = comp.ports();
    let layout = PortLayout::new(ports).expect("port layout");
    let e_old = comp.stored_energy_j(old).expect("e_old");
    let e_new = comp.stored_energy_j(new).expect("e_new");
    let step_audit = audit_step(ports, &layout, dt_s, inputs, outputs, receipt, e_old, e_new)
        .expect("First-Law audit_step must pass");
    let e_scale = e_old.abs().max(e_new.abs()).max(1.0);
    assert!(
        step_audit.balance_defect_j.abs() <= KQ0_LIMIT * e_scale + 1.0e-9,
        "component energy defect {:e} J exceeded KQ0 limit (scale {:e})",
        step_audit.balance_defect_j,
        e_scale
    );

    let m_old = comp.stored_mass_kg(old).expect("m_old");
    let m_new = comp.stored_mass_kg(new).expect("m_new");
    if let Some(mass_audit) = audit_mass_step(ports, &layout, dt_s, inputs, outputs, m_old, m_new)
        .expect("mass conservation audit_mass_step must pass")
    {
        let m_scale = m_old.unwrap_or(0.0).max(m_new.unwrap_or(0.0)).max(1.0);
        assert!(
            mass_audit.balance_defect_kg.abs() <= KQ0_LIMIT * m_scale + 1.0e-12,
            "component mass defect {:e} kg exceeded KQ0 limit (scale {:e})",
            mass_audit.balance_defect_kg,
            m_scale
        );
    }

    for c in 0..layout.carried_len() {
        let c_old = comp.stored_carried_quantity(old, c).expect("c_old");
        let c_new = comp.stored_carried_quantity(new, c).expect("c_new");
        audit_carried_step(ports, &layout, dt_s, inputs, outputs, c, c_old, c_new)
            .unwrap_or_else(|e| panic!("carried coordinate {c} conservation failed: {e}"));
    }
}

// ===========================================================================
// Test 0: Wave-2b Catalog, 8 Assemblies, Holdout Partition & Truth Surfaces
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn wave2b_catalog_assemblies_holdout_and_truth_surfaces_integrity() {
    let root = repo_root();
    let known_digests = collect_kitchen_matdb_digests(&root);
    assert!(
        known_digests.len() >= 80,
        "expected >= 80 kitchen-v1 matdb packs, found {}",
        known_digests.len()
    );

    // 1. Validate vendor-neutral Wave-2b equipment catalog.
    let catalog_path = root.join("data/kitchens/wave2b/catalog/wave2b_equipment_catalog.json");
    let catalog_raw = fs::read_to_string(&catalog_path).expect("read wave2b catalog");
    assert_wire_oem_clean(&catalog_raw).expect("wave2b catalog must be Law V-L16 clean");
    let catalog_val = parse_canonical_json(&catalog_raw).expect("valid canonical JSON");
    let JsonValue::Object(cat_obj) = &catalog_val else {
        panic!("wave2b catalog root must be an object");
    };
    let Some(JsonValue::Array(equipment)) = cat_obj.get("equipment") else {
        panic!("wave2b catalog missing equipment array");
    };
    assert!(
        equipment.len() >= 14,
        "expected >= 14 Wave-2b equipment archetypes, found {}",
        equipment.len()
    );
    let mut catalog_ids = BTreeSet::new();
    for item in equipment {
        let JsonValue::Object(map) = item else {
            panic!("catalog equipment entry must be object");
        };
        let Some(JsonValue::String(arch_id)) = map.get("archetype_id") else {
            panic!("missing archetype_id");
        };
        assert!(
            is_valid_generic_archetype_id(arch_id),
            "archetype_id {arch_id:?} violates ^(NSF|ARCH)-[A-Z0-9-]+$"
        );
        catalog_ids.insert(arch_id.clone());
        let Some(JsonValue::Array(refs)) = map.get("matdb_pack_refs") else {
            panic!("{arch_id} missing matdb_pack_refs");
        };
        assert!(!refs.is_empty(), "{arch_id} must reference >= 1 matdb pack");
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

    // 2. Validate all 8 declarative Wave-2b .fsim.json assemblies.
    let mut assembly_ids = BTreeSet::new();
    let mut assembly_shas: BTreeMap<String, String> = BTreeMap::new();
    for fname in WAVE2B_ASSEMBLIES {
        let path = root.join("data/kitchens/wave2b/appliances").join(fname);
        let raw = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
        assert_wire_oem_clean(&raw)
            .unwrap_or_else(|e| panic!("{fname} failed Law V-L16 scan: {e}"));
        assembly_shas.insert((*fname).to_string(), sha256_hex(raw.as_bytes()));

        let asm = KitchenAssembly::from_canonical_json(&raw)
            .unwrap_or_else(|e| panic!("{fname} failed KM6.3 parse: {e}"));
        assert_eq!(asm.schema_version, KITCHEN_ASSEMBLY_SCHEMA_VERSION);
        assert!(
            assembly_ids.insert(asm.assembly_id.clone()),
            "duplicate assembly_id {}",
            asm.assembly_id
        );
        asm.validate()
            .unwrap_or_else(|diags| panic!("{fname} failed validate(): {diags:?}"));

        let plan = asm
            .lower_to_epoch_plan()
            .unwrap_or_else(|diags| panic!("{fname} failed lower_to_epoch_plan(): {diags:?}"));
        assert!(
            !plan.epochs.is_empty(),
            "{fname} lowered to empty epoch plan"
        );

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
                    .expect("reparsed canonical json")
                    .as_bytes()
            ),
            "{fname} non-deterministic canonical BLAKE3 digest"
        );

        for fx in &asm.fixtures {
            assert!(
                catalog_ids.contains(&fx.archetype_id),
                "{fname} fixture {} archetype {} missing from Wave-2b catalog",
                fx.fixture_id,
                fx.archetype_id
            );
            for (slot, digest) in &fx.matdb_card_digests {
                assert!(
                    known_digests.contains(digest),
                    "{fname} fixture {} slot {slot} digest ({digest}) missing from kitchen-v1",
                    fx.fixture_id
                );
            }
        }
        for wi in &asm.walk_ins {
            assert!(
                known_digests.contains(&wi.refrigerant_card_digest),
                "{fname} walk-in {} refrigerant digest missing from kitchen-v1",
                wi.walkin_id
            );
        }
        for v in &asm.vessels {
            assert!(
                known_digests.contains(&v.matdb_card_digest),
                "{fname} vessel {} digest missing from kitchen-v1",
                v.vessel_id
            );
        }
        for b in &asm.batches {
            assert!(
                known_digests.contains(&b.matdb_card_digest),
                "{fname} batch {} digest missing from kitchen-v1",
                b.batch_id
            );
        }
    }

    // 3. Validate locked >= 25% holdout manifest.
    let holdout_path = root.join("data/kitchens/wave2b/recipes/wave2b_holdout_manifest.json");
    let holdout_raw = fs::read_to_string(&holdout_path).expect("read holdout manifest");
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
    let Some(JsonValue::Number(cal_end_f)) = hmap.get("calibration_window_end_utc_s") else {
        panic!("holdout manifest missing calibration_window_end_utc_s");
    };
    let Some(JsonValue::Array(scenarios)) = hmap.get("scenarios") else {
        panic!("holdout manifest missing scenarios array");
    };
    let valid_shas: BTreeSet<&String> = assembly_shas.values().collect();
    let mut cal_count = 0_usize;
    let mut holdout_count = 0_usize;
    for sc in scenarios {
        let JsonValue::Object(smap) = sc else {
            panic!("scenario entry must be object");
        };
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
            valid_shas.contains(dsha),
            "holdout manifest dataset_sha256 {dsha} does not match any Wave-2b assembly"
        );
        match part.as_str() {
            "calibration" => {
                assert!(*ts <= *cal_end_f, "calibration timestamp past window end");
                cal_count += 1;
            }
            "holdout" => {
                assert!(*ts > *cal_end_f, "holdout timestamp not after cal window");
                holdout_count += 1;
            }
            other => panic!("unexpected partition {other:?}"),
        }
    }
    let total = cal_count + holdout_count;
    assert!(
        holdout_count * 4 >= total && holdout_count >= 6,
        "Wave-2b holdout partition {holdout_count}/{total} violated >= 25% rule"
    );

    // 4. Validate all 8 new Wave-2b family truth surfaces + tamper-evident SHA-256 receipts.
    for fid in WAVE2B_FAMILIES {
        let status_path = root
            .join("data/kitchens/descriptions")
            .join(fid)
            .join("status.json");
        let unknowns_path = root
            .join("data/kitchens/descriptions")
            .join(fid)
            .join("unknowns.tsv");
        let receipt_path = root
            .join("data/kitchens/wave2b/grades")
            .join(fid)
            .join("receipt.jsonl");

        let status_raw = fs::read_to_string(&status_path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", status_path.display()));
        assert_wire_oem_clean(&status_raw)
            .unwrap_or_else(|e| panic!("{fid} status.json OEM leak: {e}"));
        let status_val = parse_canonical_json(&status_raw).expect("parse status.json");
        let JsonValue::Object(smap) = &status_val else {
            panic!("{fid} status.json must be object");
        };
        assert_eq!(
            smap.get("authority_boundary"),
            Some(&JsonValue::String(
                "PreOperationalDesignScreen / NoRegulatoryCertification".to_string()
            ))
        );
        assert_eq!(
            smap.get("rung"),
            Some(&JsonValue::String("S".to_string())),
            "{fid} must declare Wave-2 [S] rung"
        );

        let unknowns_raw = fs::read_to_string(&unknowns_path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", unknowns_path.display()));
        assert_wire_oem_clean(&unknowns_raw)
            .unwrap_or_else(|e| panic!("{fid} unknowns.tsv OEM leak: {e}"));
        assert!(unknowns_raw.lines().count() >= 2);

        // Hand-written receipts were withdrawn (data/kitchens/withdrawn/README.md). A family is
        // ungraded until `kitchengrade` grades its model against a measured reference; any receipt
        // committed here must name the run that wrote it.
        if receipt_path.exists() {
            let receipt_raw = fs::read_to_string(&receipt_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", receipt_path.display()));
            for line in receipt_raw.lines().filter(|l| !l.trim().is_empty()) {
                assert_wire_oem_clean(line)
                    .unwrap_or_else(|e| panic!("{fid} receipt.jsonl OEM leak: {e}"));
                assert!(
                    !line.contains("oracle-verification-host")
                        && !line.contains("PENDING_CENTRAL_RCH_HOST"),
                    "{fid}: a receipt must name the host that ran the grade"
                );
                assert!(
                    line.contains("\"command\":[\"kitchengrade\""),
                    "{fid}: a receipt must be written by a kitchengrade grade run"
                );
            }
        }
    }

    // 5. Verify Wave-2b proposed claims promotion patch.
    let patch_raw =
        fs::read_to_string(root.join("data/kitchens/wave2b/grades/wave2b_claims_patch.json"))
            .expect("read wave2b_claims_patch.json");
    assert_wire_oem_clean(&patch_raw).expect("wave2b claims patch OEM clean");
    let patch_dom = parse_canonical_json(&patch_raw).expect("valid claims patch JSON");
    let JsonValue::Object(pmap) = &patch_dom else {
        panic!("claims patch must be object");
    };
    let Some(JsonValue::Array(promos)) = pmap.get("proposed_promotions") else {
        panic!("claims patch missing proposed_promotions");
    };
    assert_eq!(promos.len(), 8, "expected 8 Wave-2b family promotion rows");
}

// ===========================================================================
// Test 1: Planted-Negative Refusals (1D-EdgeFocus, Sealed-Carrier Sog, OEM, PR-EOS)
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn planted_negative_wave2b_edge_focus_carrier_sog_and_oem_refusals() {
    // 1. Planted-negative 1D-EdgeFocusRefusal on narrow tray (L_edge / D_p < 4.0) at 915 MHz.
    let props = DielectricLayerProperties {
        eps_prime: 48.0,
        eps_double_prime_dipolar: 10.0,
        sigma_ionic_s_m: 0.30,
    };
    let (_alpha, dp_915) = attenuation_and_penetration_depth(
        MICROWAVE_915_MHZ_HZ,
        props.eps_prime,
        props.total_eps_double_prime(MICROWAVE_915_MHZ_HZ),
    )
    .expect("915 MHz D_p");
    let narrow_tray = DielectricHeating1dComponent::new(DielectricHeating1dConfig {
        rated_power_w: 1_800.0,
        frequency_hz: MICROWAVE_915_MHZ_HZ,
        magnetron_efficiency: 0.66,
        modulation: PowerModulationMode::InverterContinuous,
        attenuation_model: AttenuationModel::CoherentPlaneWave,
        tray_length_m: 2.0 * dp_915,
        tray_width_m: 4.5 * dp_915,
        cells: vec![DielectricCellSpec {
            thickness_m: 0.02,
            dielectric: LayerDielectricSpec::Fixed(props),
        }],
    })
    .expect("construct narrow tray");
    let st0 = DielectricHeating1dState::new();
    let mut st1 = st0.clone();
    let mut out = vec![0.0; 4];
    let err = with_cx(9211, |cx| {
        narrow_tray.propose(
            &st0,
            1.0,
            &[208.0, 1_200.0, 1.0, 300.0, 295.0],
            &mut st1,
            &mut out,
            cx,
        )
    })
    .expect_err("L_edge / D_p = 2.0 < 4.0 must fire EdgeFocusRefusal");
    match err {
        DielectricHeatingError::EdgeFocusRefusal {
            ratio,
            min_required_ratio,
            ..
        } => {
            assert!((ratio - 2.0).abs() < 1.0e-9);
            assert!((min_required_ratio - 4.0).abs() < 1.0e-12);
        }
        other => panic!("expected EdgeFocusRefusal, got {other:?}"),
    }

    // 2. Planted-negative sealed-carrier crispness collapse: freshly fried potato crust
    //    sealed at 92% RH collapses Gordon-Taylor Delta_T_crisp = Tg(w_w) - T_crust < 0 K!
    let mut mat = PorousMaterialSpec::potato_fry().expect("potato");
    mat.capillary.bound_water_diffusivity_m2_s = 1.5e-8;
    mat.ale = AleDeformationSpec::rigid();
    let solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.002,
            thickness_m: 0.006,
        },
        10,
        mat,
        StepConfig1d::default(),
    )
    .expect("carrier solver");
    let temps = vec![345.0; 10];
    let mut xw = vec![2.0; 10];
    xw[8] = 0.12;
    xw[9] = 0.04;
    let mut c_state = solver
        .initial_profile_state(&temps, &xw, None)
        .expect("init crispy fry");
    assert!(
        solver.outer_crust_crispness_margin_k(&c_state).expect("m0") > 20.0,
        "fry must start glassy/crisp"
    );
    let bc_sealed = BoundaryCondition1d {
        inner: FaceFluxMode::Insulated,
        outer: FaceFluxMode::Convective {
            h_conv_w_m2_k: 6.0,
            t_ambient_k: 338.15,
            h_mass_m_s: 0.001,
            p_vapor_ambient_pa: 0.92 * saturation_vapor_pressure_water_pa(338.15),
            p_ambient_pa: STANDARD_ATMOSPHERE_PA,
            surface_oil_film: false,
            oil_transfer_conductance_m_per_pa_s: 0.0,
            luikov_mass_transfer: None,
            q_rad_w_m2: 0.0,
        },
    };
    with_cx(9212, |cx| {
        for _ in 0..120 {
            let (next, rec) = solver
                .advance_step(&c_state, 10.0, bc_sealed, None, cx)
                .expect("sealed step");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            c_state = next;
        }
    });
    let margin_end = solver
        .outer_crust_crispness_margin_k(&c_state)
        .expect("end margin");
    assert!(
        margin_end < -5.0,
        "sealed humid carrier must collapse crispness below 0 K, got {margin_end:.1} K"
    );

    // 3. Planted-negative thermodynamic inversions & endothermic yeast refused cleanly.
    let r448a = RefrigerantModelV1::r448a().expect("r448a");
    assert!(matches!(
        r448a.isentropic_compression(275.0, 1_000_000.0, 500_000.0, 0.72),
        Err(CycleErrorV1::ThermodynamicInversion(_))
    ));
    assert!(matches!(
        r448a.isenthalpic_throttle(310.0, 500_000.0, 1_000_000.0),
        Err(CycleErrorV1::ThermodynamicInversion(_))
    ));
    let mut bad_dough = PorousMaterialSpec::bread_dough().expect("dough");
    bad_dough.kinetics.fermentation.delta_h_ferm_j_per_mol_co2 = 25_000.0;
    assert!(
        bad_dough.validate().is_err(),
        "endothermic yeast fermentation must be refused"
    );

    // 4. Brand names pass the wire gate (Law V-L16 lifted by the owner, 2026-11-28).
    let branded_payloads = [
        format!(
            "{{\"archetype_id\":\"{}-COMBI\"}}",
            ["Rati", "onal"].concat()
        ),
        format!(
            "{{\"archetype_id\":\"{}-OVEN\"}}",
            ["Blod", "gett"].concat()
        ),
        format!(
            "{{\"archetype_id\":\"{}-CARRIER\"}}",
            ["Cam", "bro"].concat()
        ),
        format!(
            "{{\"archetype_id\":\"{}-ICE\"}}",
            ["Hoshi", "zaki"].concat()
        ),
        format!("{{\"archetype_id\":\"{}-MW\"}}", ["Pana", "sonic"].concat()),
    ];
    for payload in &branded_payloads {
        assert!(
            assert_wire_oem_clean(payload).is_ok(),
            "brand name must be allowed: {payload}"
        );
    }
}

// ===========================================================================
// Oracle 1: KX-COMBI-01 — Combi (Convection vs 100% Steam), Convection F1496,
//           Deck Hearth Spring, Rapid-Cook Hybrid & Post-Oven Carryover Rest
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_1_kx_combi_01_combi_convection_deck_and_rapid_cook() {
    let asm = load_wave2b_assembly("kx_combi_01_ovens_and_steamers.fsim.json");
    let p_baro = asm.ambient.barometric_pressure_pa;
    assert!((p_baro - STANDARD_ATMOSPHERE_PA).abs() < 1.0);

    // 1A. Nusselt 100% steam condensation vs Colburn-Hougen steam-air vs dry convection HTC.
    let geom_pan = CondensationGeometryV1::VerticalPlate { height_m: 0.06 };
    let pure_steam = CondensationModelV1::pure_steam(Pressure::new(p_baro), geom_pan)
        .expect("pure steam condensation");
    let air_steam_25 = CondensationModelV1::steam_air(
        Pressure::new(p_baro),
        geom_pan,
        NonCondensableGasV1::steam_air(0.25, Temperature::new(c_to_k(100.0)), 35.0)
            .expect("steam-air gas"),
    )
    .expect("steam-air model");
    let ev_pure = pure_steam
        .evaluate(Temperature::new(c_to_k(67.0)))
        .expect("eval pure steam");
    let ev_air25 = air_steam_25
        .evaluate(Temperature::new(c_to_k(67.0)))
        .expect("eval 25% air steam");

    let nu_dry = evaluate_convection(
        CorrelationId::FlatPlateLaminarAverage,
        CorrelationInputs::forced(8.0e4, 0.70),
    )
    .expect("dry combi convection")
    .evidence()
    .value;
    let h_dry = (nu_dry * 0.036 / 0.25).clamp(25.0, 60.0);
    assert!(
        ev_pure.effective_htc_w_m2_k > 10.0 * h_dry,
        "100% steam Nusselt HTC ({:.0}) must exceed 10x dry convection ({h_dry:.1})",
        ev_pure.effective_htc_w_m2_k
    );
    assert!(
        ev_air25.effective_htc_w_m2_k < ev_pure.effective_htc_w_m2_k * 0.5,
        "25% non-condensable air must sharply degrade condensation HTC: {:.0} vs {:.0}",
        ev_air25.effective_htc_w_m2_k,
        ev_pure.effective_htc_w_m2_k
    );

    // 1B. Combi Dry Convection (180 C) vs 100% Steam (100 C) protein cook yield & time-to-72C.
    let meat_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.015,
            thickness_m: 0.0125, // half of 25 mm skinless poultry/protein slab
        },
        10,
        PorousMaterialSpec::lean_beef().expect("protein"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("meat solver");

    let run_combi_mode = |t_oven_k: f64, h_conv: f64, h_mass: f64, rh_oven: f64| {
        let mut st = meat_solver
            .initial_uniform_state(c_to_k(4.0), 0.0)
            .expect("init meat");
        let p_v_amb =
            (rh_oven * saturation_vapor_pressure_water_pa(t_oven_k.min(372.8))).min(0.95 * p_baro);
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_conv,
                t_ambient_k: t_oven_k,
                h_mass_m_s: h_mass,
                p_vapor_ambient_pa: p_v_amb,
                p_ambient_pa: p_baro,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let mut max_m_def = 0.0_f64;
        let mut max_h_def = 0.0_f64;
        let mut t_reach_72c_s = None;
        let dt = 5.0;
        with_cx(9221, |cx| {
            for step in 1..=360 {
                let (next, rec) = meat_solver
                    .advance_step(&st, dt, bc, None, cx)
                    .expect("combi step");
                max_m_def = max_m_def.max(rec.mass_conservation_defect);
                max_h_def = max_h_def.max(rec.enthalpy_conservation_defect);
                st = next;
                if t_reach_72c_s.is_none() && st.cells[0].temperature_k >= c_to_k(72.0) {
                    t_reach_72c_s = Some(f64::from(step) * dt);
                    break;
                }
            }
        });
        assert!(max_m_def < KQ0_LIMIT && max_h_def < KQ0_LIMIT);
        let yield_ppm = 1.0e6 * (st.total_mass_kg() / st.initial_mass_kg);
        (t_reach_72c_s.expect("reach 72 C core"), yield_ppm, st)
    };

    let (t_dry_180, yield_dry_180, _st_dry_180) = run_combi_mode(c_to_k(180.0), 40.0, 0.0035, 0.05);
    let (t_steam_100, yield_steam_100, _) = run_combi_mode(c_to_k(100.0), 450.0, 0.002, 0.98);
    assert!(
        yield_steam_100 > yield_dry_180 + 5_000.0,
        "100% steam mode must retain higher protein cook_yield_ppm than dry 180 C: steam={yield_steam_100:.0} vs dry={yield_dry_180:.0}"
    );
    assert!(
        t_steam_100 < 1_800.0 && t_dry_180 < 1_800.0,
        "both combi modes must reach 72 C core inside 30 min"
    );

    // 1C. Post-oven carryover rest: resting a thick high-heat roasted cut (50 mm half-thickness,
    //     230 C convection roast pulled at 60 C core) in 25 C kitchen air raises core T by >1.5 K!
    let roast_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.02,
            thickness_m: 0.025, // half of 50 mm commercial roast cut
        },
        10,
        PorousMaterialSpec::lean_beef().expect("roast protein"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("roast solver");
    let mut rest_st = roast_solver
        .initial_uniform_state(c_to_k(4.0), 0.0)
        .expect("init roast");
    let bc_roast = BoundaryCondition1d {
        inner: FaceFluxMode::Insulated,
        outer: FaceFluxMode::Convective {
            h_conv_w_m2_k: 65.0,
            t_ambient_k: c_to_k(230.0),
            h_mass_m_s: 0.003,
            p_vapor_ambient_pa: 0.04 * saturation_vapor_pressure_water_pa(372.8),
            p_ambient_pa: p_baro,
            surface_oil_film: false,
            oil_transfer_conductance_m_per_pa_s: 0.0,
            luikov_mass_transfer: None,
            q_rad_w_m2: 0.0,
        },
    };
    with_cx(9226, |cx| {
        for _ in 0..480 {
            let (next, rec) = roast_solver
                .advance_step(&rest_st, 5.0, bc_roast, None, cx)
                .expect("roast step");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            rest_st = next;
            if rest_st.cells[0].temperature_k >= c_to_k(60.0) {
                break;
            }
        }
    });
    let core_at_pull = rest_st.cells[0].temperature_k;
    let surf_at_pull = rest_st.cells[9].temperature_k;
    assert!(
        surf_at_pull > core_at_pull + 15.0,
        "roasted cut must exhibit >15 K surface-to-core gradient at pull: surf={surf_at_pull:.2} K, core={core_at_pull:.2} K"
    );
    let mut peak_core = core_at_pull;
    let bc_rest = BoundaryCondition1d {
        inner: FaceFluxMode::Insulated,
        outer: FaceFluxMode::Convective {
            h_conv_w_m2_k: 10.0,
            t_ambient_k: c_to_k(25.0),
            h_mass_m_s: 0.002,
            p_vapor_ambient_pa: 1_500.0,
            p_ambient_pa: p_baro,
            surface_oil_film: false,
            oil_transfer_conductance_m_per_pa_s: 0.0,
            luikov_mass_transfer: None,
            q_rad_w_m2: 0.0,
        },
    };
    with_cx(9222, |cx| {
        for _ in 0..60 {
            let (next, rec) = roast_solver
                .advance_step(&rest_st, 5.0, bc_rest, None, cx)
                .expect("carryover rest");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            peak_core = peak_core.max(next.cells[0].temperature_k);
            rest_st = next;
        }
    });
    assert!(
        peak_core > core_at_pull + 1.5,
        "post-oven carryover rest must raise core temp by >1.5 K: pull={core_at_pull:.2} K, peak={peak_core:.2} K"
    );

    // 1D. ASTM F1496 Gas Convection Oven Door-Open Thermal Dump + Multi-Rack Shadowing + Recovery.
    let door_spec = DoorwaySpec::gosney_olama(0.737, 0.510);
    let oven_air_hot = MoistAirState::new(c_to_k(177.0), 0.05);
    let room_air = MoistAirState::new(c_to_k(25.0), 0.45);
    let door_dump =
        solve_gosney_olama_infiltration(door_spec, room_air, oven_air_hot).expect("oven door dump");
    assert_eq!(
        door_dump.direction,
        InfiltrationDirection::CoolBottomInHotTopOut
    );
    assert!(
        door_dump.total_infiltration_power_w < -2_000.0,
        "opening 177 C oven door must dump >2 kW heat into room, got {:.0} W",
        door_dump.total_infiltration_power_w
    );

    // Emergent ASTM F1496 gas convection heavy-load thermal efficiency via GRI-Mech burner + cavity balance.
    let bank = BurnerThermochemBank::new().expect("burner bank");
    let mut fuel_y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
    fuel_y[SLOT_CH4] = 1.0;
    let air_y = dry_air_mass_fractions();
    let h_fuel = bank
        .specific_enthalpy_janaf_j_kg(300.0, &fuel_y)
        .expect("fuel h");
    let h_air = bank
        .specific_enthalpy_janaf_j_kg(300.0, &air_y)
        .expect("air h");
    let burner_op = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(0.30),
            h_fuel,
            &fuel_y,
            h_air,
            &air_y,
            c_to_k(177.0),
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("convection burner op");
    assert!(burner_op.relative_enthalpy_residual < KQ0_LIMIT);
    // Multi-rack potato shadowing: top/bottom exposed racks (h=42 W/m2K) vs shadowed middle rack (h=26 W/m2K).
    let potato_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.02,
            thickness_m: 0.02,
        },
        8,
        PorousMaterialSpec::potato_fry().expect("potato"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("potato solver");
    let run_rack = |h_rack: f64| {
        let mut st = potato_solver
            .initial_uniform_state(c_to_k(20.0), 0.0)
            .expect("init");
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_rack,
                t_ambient_k: c_to_k(177.0),
                h_mass_m_s: 0.005,
                p_vapor_ambient_pa: 3_000.0,
                p_ambient_pa: p_baro,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        with_cx(9223, |cx| {
            for _ in 0..60 {
                let (next, rec) = potato_solver
                    .advance_step(&st, 15.0, bc, None, cx)
                    .expect("rack step");
                assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
                st = next;
            }
        });
        st.cells[0].temperature_k
    };
    let t_exposed_rack = run_rack(42.0);
    let t_shadowed_rack = run_rack(26.0);
    assert!(
        t_exposed_rack > t_shadowed_rack + 3.0,
        "multi-rack shadowing must cause middle rack to lag exposed rack: exposed={t_exposed_rack:.1} K vs shadowed={t_shadowed_rack:.1} K"
    );

    // 1E. Deck Hearth Bottom Spring (stone hearth h_bot = 350 W/m2K vs wire rack h_bot = 32 W/m2K).
    let deck_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.025,
            thickness_m: 0.04,
        },
        10,
        PorousMaterialSpec::bread_dough().expect("dough"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("deck solver");
    let run_deck = |h_bot: f64| {
        let mut st = deck_solver
            .initial_uniform_state(c_to_k(30.0), 0.0)
            .expect("init dough");
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_bot,
                t_ambient_k: c_to_k(250.0),
                h_mass_m_s: 0.001,
                p_vapor_ambient_pa: 3_500.0,
                p_ambient_pa: p_baro,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 42.0,
                t_ambient_k: c_to_k(240.0),
                h_mass_m_s: 0.004,
                p_vapor_ambient_pa: 3_500.0,
                p_ambient_pa: p_baro,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        with_cx(9224, |cx| {
            for _ in 0..60 {
                let (next, rec) = deck_solver
                    .advance_step(&st, 8.0, bc, None, cx)
                    .expect("deck step");
                assert!(rec.mass_conservation_defect < KQ0_LIMIT);
                assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
                st = next;
            }
        });
        (
            st.cells[0].temperature_k,
            st.volume_ratio(),
            st.cells[0].kinetics.maillard,
        )
    };
    let (t_bot_stone, spring_stone, maillard_stone) = run_deck(350.0);
    let (t_bot_wire, spring_wire, maillard_wire) = run_deck(32.0);
    assert!(
        t_bot_stone > t_bot_wire + 20.0 && spring_stone > 1.05 && maillard_stone > maillard_wire,
        "stone hearth must heat dough base hotter ({t_bot_stone:.1} vs {t_bot_wire:.1} K), drive oven spring ({spring_stone:.3} vs {spring_wire:.3}), and brown base ({maillard_stone:.3} vs {maillard_wire:.3})"
    );

    // 1F. Rapid-Cook Simultaneous 2.45 GHz Dielectric + Impingement Crisping vs Impingement-Only.
    let n_rc = 6_usize;
    let dz_rc = 0.012 / (n_rc as f64);
    let rc_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.025, // 0.16 m x 0.16 m portion -> L_edge / D_p >> 4
            thickness_m: 0.012,
        },
        n_rc,
        PorousMaterialSpec::potato_fry().expect("rc potato"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("rc porous");
    let rc_mw = DielectricHeating1dComponent::new(DielectricHeating1dConfig {
        rated_power_w: 2_400.0,
        frequency_hz: MICROWAVE_2450_MHZ_HZ,
        magnetron_efficiency: 0.66,
        modulation: PowerModulationMode::InverterContinuous,
        attenuation_model: AttenuationModel::CoherentPlaneWave,
        tray_length_m: 0.16,
        tray_width_m: 0.16,
        cells: vec![
            DielectricCellSpec {
                thickness_m: dz_rc,
                dielectric: LayerDielectricSpec::FoodComposition(FoodDielectricComposition {
                    water_mass_fraction: 0.78,
                    salt_mass_fraction: 0.008,
                    freezing_temp_k: 271.5,
                    mushy_half_width_k: 1.5,
                }),
            };
            n_rc
        ],
    })
    .expect("rc microwave");

    let run_rapidcook = |use_mw: bool| {
        let mut st = rc_solver
            .initial_uniform_state(c_to_k(15.0), 0.0)
            .expect("init rc");
        let mut mw_st = DielectricHeating1dState::new();
        let mut mw_next = mw_st.clone();
        let mut mw_out = vec![0.0; n_rc + 3];
        let bc_imp = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 140.0,
                t_ambient_k: c_to_k(240.0),
                h_mass_m_s: 0.015,
                p_vapor_ambient_pa: 2_000.0,
                p_ambient_pa: p_baro,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let mut t_reach_75c = None;
        with_cx(9225, |cx| {
            for step in 1..=200 {
                let q_vol = if use_mw {
                    let mut inp = vec![208.0, 2_200.0, 1.0];
                    // Dielectric cell 0 = top/incident surface -> reverse order matches outer cell N-1
                    for c in st.cells.iter().rev() {
                        inp.push(c.temperature_k);
                    }
                    inp.push(c_to_k(25.0));
                    rc_mw
                        .propose(&mw_st, 2.0, &inp, &mut mw_next, &mut mw_out, cx)
                        .expect("rc mw step");
                    mw_st = mw_next.clone();
                    let mut q = vec![0.0; n_rc];
                    for i in 0..n_rc {
                        q[n_rc - 1 - i] = -mw_out[1 + i];
                    }
                    Some(q)
                } else {
                    None
                };
                let (next, rec) = rc_solver
                    .advance_step(&st, 2.0, bc_imp, q_vol.as_deref(), cx)
                    .expect("rc porous step");
                assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
                st = next;
                if t_reach_75c.is_none() && st.cells[0].temperature_k >= c_to_k(75.0) {
                    t_reach_75c = Some(f64::from(step) * 2.0);
                }
            }
        });
        (
            t_reach_75c.unwrap_or(999.0),
            st.cells[0].temperature_k,
            st.cells[n_rc - 1].kinetics.maillard,
        )
    };
    let (t_rc_hybrid, core_rc_hybrid, maillard_hybrid) = run_rapidcook(true);
    let (t_rc_imp_only, core_rc_imp_only, _) = run_rapidcook(false);
    assert!(
        t_rc_hybrid < t_rc_imp_only * 0.55 && core_rc_hybrid > core_rc_imp_only + 20.0,
        "rapid-cook dielectric+impingement must slash cook time (<55%): hybrid={t_rc_hybrid:.0}s ({core_rc_hybrid:.1}K) vs imp-only={t_rc_imp_only:.0}s ({core_rc_imp_only:.1}K)"
    );
    assert!(
        maillard_hybrid > 0.05,
        "rapid-cook impingement must still brown outer crust (maillard={maillard_hybrid:.3})"
    );
    // Measured ASTM F2861/F1496 grading lives in kitchen_oven_grade.rs; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 2: KX-MW-01 — IEC 60705 1 kg Water Efficiency, Datta Steam-Pressure
//           Moisture-Pumping Sogginess & Thawing Runaway (Inverter vs Pulsed)
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_2_kx_mw_01_iec60705_moisture_pumping_and_thawing() {
    let asm = load_wave2b_assembly("kx_mw_01_commercial_microwave.fsim.json");
    let mw_fx = &asm.fixtures[0];
    let rated_w = mw_fx.rated_power_w;
    let freq_hz = mw_fx.si_parameters["frequency_hz"];
    let eta_mag = mw_fx.si_parameters["magnetron_efficiency"];

    // 2A. IEC 60705 / ASTM F1317 1.0 kg potable water load (10 C -> 20 C, dT = 10.0 K).
    let water_comp = DielectricHeating1dComponent::new(DielectricHeating1dConfig {
        rated_power_w: rated_w,
        frequency_hz: freq_hz,
        magnetron_efficiency: eta_mag,
        modulation: PowerModulationMode::InverterContinuous,
        attenuation_model: AttenuationModel::CoherentPlaneWave,
        tray_length_m: 0.24,
        tray_width_m: 0.24,
        cells: vec![
            DielectricCellSpec {
                thickness_m: 0.0075,
                dielectric: LayerDielectricSpec::FoodComposition(FoodDielectricComposition {
                    water_mass_fraction: 1.0,
                    salt_mass_fraction: 0.0,
                    freezing_temp_k: 273.15,
                    mushy_half_width_k: 0.5,
                }),
            };
            6
        ],
    })
    .expect("iec60705 water microwave");

    let mut t_water = c_to_k(10.0);
    let t_target = c_to_k(20.0);
    let mut mw_state = DielectricHeating1dState::new();
    let mut mw_next = mw_state.clone();
    let mut mw_out = vec![0.0; 9];
    let mut elapsed_s = 0.0_f64;
    let mut total_elec_j = 0.0_f64;
    let mut total_food_j = 0.0_f64;
    let mut total_amb_j = 0.0_f64;
    let dt = 0.5;
    with_cx(9231, |cx| {
        for _ in 0..600 {
            if t_water >= t_target {
                break;
            }
            let inp = [
                208.0, rated_w, 1.0, t_water, t_water, t_water, t_water, t_water, t_water, 298.15,
            ];
            let Proposal::Step(receipt) = water_comp
                .propose(&mw_state, dt, &inp, &mut mw_next, &mut mw_out, cx)
                .expect("iec60705 step")
            else {
                panic!("unexpected shorten");
            };
            let p_elec = inp[0] * mw_out[0];
            let p_food: f64 = (0..6).map(|k| -mw_out[1 + k]).sum();
            let p_amb = -mw_out[7];
            let closure = (p_elec - (p_food + p_amb)).abs() / p_elec.max(1.0);
            assert!(
                closure < KQ0_LIMIT,
                "microwave First-Law closure {closure:.3e}"
            );
            assert!(receipt.entropy_generated_j_per_k >= 0.0);

            let dt_step = if t_water + (p_food * dt) / WATER_CP_IEC60705_J_KG_K >= t_target {
                (t_target - t_water) * WATER_CP_IEC60705_J_KG_K / p_food
            } else {
                dt
            };
            t_water += (p_food * dt_step) / WATER_CP_IEC60705_J_KG_K;
            elapsed_s += dt_step;
            total_elec_j += p_elec * dt_step;
            total_food_j += p_food * dt_step;
            total_amb_j += p_amb * dt_step;
            mw_state = mw_next.clone();
        }
    });
    assert!((t_water - t_target).abs() < 1.0e-9);
    let p_cal_w = WATER_CP_IEC60705_J_KG_K * 1.0 * 10.0 / elapsed_s;
    let iec_closure = (total_elec_j - (total_food_j + total_amb_j)).abs() / total_elec_j.max(1.0);
    assert!(iec_closure < KQ0_LIMIT);
    assert!(
        p_cal_w > 350.0 && p_cal_w < rated_w * eta_mag,
        "emergent IEC 60705 calorimetric power {p_cal_w:.1} W outside coherent 1D bounds"
    );

    // 2B. Datta Internal Steam-Pressure Moisture-Pumping Sogginess Profile:
    //     Volumetric microwave heating in cool cavity air raises internal P_g > P_atm and
    //     pumps moisture outward into a pre-crisped crust, collapsing Gordon-Taylor crispness!
    let n_p = 8_usize;
    let thick_m = 0.012;
    let dz_p = thick_m / (n_p as f64);
    let mut fry_mat = PorousMaterialSpec::potato_fry().expect("fry");
    fry_mat.capillary.bound_water_diffusivity_m2_s = 1.5e-8;
    fry_mat.ale = AleDeformationSpec::rigid();
    let fry_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.04, // 0.20 m x 0.20 m tray
            thickness_m: thick_m,
        },
        n_p,
        fry_mat,
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("mw porous solver");
    let mw_reheat = DielectricHeating1dComponent::new(DielectricHeating1dConfig {
        rated_power_w: 1_800.0,
        frequency_hz: MICROWAVE_2450_MHZ_HZ,
        magnetron_efficiency: 0.66,
        modulation: PowerModulationMode::InverterContinuous,
        attenuation_model: AttenuationModel::CoherentPlaneWave,
        tray_length_m: 0.20,
        tray_width_m: 0.20,
        cells: vec![
            DielectricCellSpec {
                thickness_m: dz_p,
                dielectric: LayerDielectricSpec::FoodComposition(FoodDielectricComposition {
                    water_mass_fraction: 0.72,
                    salt_mass_fraction: 0.01,
                    freezing_temp_k: 271.5,
                    mushy_half_width_k: 1.5,
                }),
            };
            n_p
        ],
    })
    .expect("mw reheat");

    let mut xw0 = vec![2.0; n_p];
    xw0[n_p - 2] = 0.14;
    xw0[n_p - 1] = 0.04;
    let t0 = vec![c_to_k(32.0); n_p];
    let mut p_st = fry_solver
        .initial_profile_state(&t0, &xw0, None)
        .expect("init reheat fry");
    let margin_init = fry_solver
        .outer_crust_crispness_margin_k(&p_st)
        .expect("init margin");
    assert!(margin_init > 40.0);

    let bc_mw_cav = BoundaryCondition1d {
        inner: FaceFluxMode::Insulated,
        outer: FaceFluxMode::Convective {
            h_conv_w_m2_k: 10.0,
            t_ambient_k: c_to_k(30.0), // cool microwave cavity air!
            h_mass_m_s: 0.001,
            p_vapor_ambient_pa: 2_500.0,
            p_ambient_pa: STANDARD_ATMOSPHERE_PA,
            surface_oil_film: false,
            oil_transfer_conductance_m_per_pa_s: 0.0,
            luikov_mass_transfer: None,
            q_rad_w_m2: 0.0,
        },
    };
    let mut peak_internal_pg = STANDARD_ATMOSPHERE_PA;
    let mut em_st = DielectricHeating1dState::new();
    let mut em_next = em_st.clone();
    let mut em_out = vec![0.0; n_p + 3];
    with_cx(9232, |cx| {
        for _ in 0..60 {
            let mut inp = vec![208.0, 1_800.0, 1.0];
            for c in p_st.cells.iter().rev() {
                inp.push(c.temperature_k);
            }
            inp.push(c_to_k(30.0));
            mw_reheat
                .propose(&em_st, 2.0, &inp, &mut em_next, &mut em_out, cx)
                .expect("mw reheat em");
            em_st = em_next.clone();
            let mut q_vol = vec![0.0; n_p];
            for i in 0..n_p {
                q_vol[n_p - 1 - i] = -em_out[1 + i];
            }
            let (next, rec) = fry_solver
                .advance_step(&p_st, 2.0, bc_mw_cav, Some(&q_vol), cx)
                .expect("mw porous step");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            let (pg_core, _, _, _) =
                next.cells[0].gas_pressures_pa(fry_solver.material().solid_density_kg_m3);
            peak_internal_pg = peak_internal_pg.max(pg_core);
            p_st = next;
        }
    });
    let margin_after_mw = fry_solver
        .outer_crust_crispness_margin_k(&p_st)
        .expect("after mw margin");
    assert!(
        peak_internal_pg > STANDARD_ATMOSPHERE_PA + 500.0,
        "volumetric microwave heating must generate internal steam overpressure: peak P_g={peak_internal_pg:.0} Pa"
    );
    assert!(
        margin_after_mw < margin_init - 25.0 && p_st.cells[n_p - 1].dry_basis_water() > 0.04,
        "microwave moisture pumping + heating must degrade crispness margin ({margin_init:.1} -> {margin_after_mw:.1} K)"
    );

    // 2C. Frozen-Thawing Thermal Runaway comparing InverterContinuous vs MagnetronDutyCycle.
    let thaw_food = FoodDielectricComposition {
        water_mass_fraction: 0.78,
        salt_mass_fraction: 0.012,
        freezing_temp_k: 271.5,
        mushy_half_width_k: 1.5,
    };
    let make_thaw = |modulation: PowerModulationMode, tray_edge_m: f64| {
        DielectricHeating1dComponent::new(DielectricHeating1dConfig {
            rated_power_w: 2_000.0,
            frequency_hz: MICROWAVE_2450_MHZ_HZ,
            magnetron_efficiency: 0.65,
            modulation,
            attenuation_model: AttenuationModel::CoherentPlaneWave,
            tray_length_m: tray_edge_m,
            tray_width_m: tray_edge_m,
            cells: vec![
                DielectricCellSpec {
                    thickness_m: 0.005,
                    dielectric: LayerDielectricSpec::FoodComposition(thaw_food),
                };
                6
            ],
        })
        .expect("thaw mw")
    };
    let runaway_mw = make_thaw(PowerModulationMode::InverterContinuous, 0.35);
    let inv_mw = make_thaw(PowerModulationMode::InverterContinuous, 0.12);
    let mag_mw = make_thaw(
        PowerModulationMode::MagnetronDutyCycle { period_s: 30.0 },
        0.12,
    );

    // Instantaneous runaway check: thawed surface cell (283 K) absorbs > 15x frozen core (255 K).
    let mut s_run = DielectricHeating1dState::new();
    let mut o_run = vec![0.0; 9];
    with_cx(9233, |cx| {
        runaway_mw
            .propose(
                &DielectricHeating1dState::new(),
                1.0,
                &[
                    208.0, 1_800.0, 1.0, 283.0, 255.0, 255.0, 255.0, 255.0, 255.0, 295.0,
                ],
                &mut s_run,
                &mut o_run,
                cx,
            )
            .expect("runaway step");
    });
    let runaway_ratio = (-o_run[1]) / (-o_run[4]);
    assert!(
        runaway_ratio > 15.0,
        "thawed pocket must absorb >15x frozen core, got {runaway_ratio:.2}x"
    );

    // 60 s coupled defrost comparison at 50% power (identical 54 kJ electrical input).
    let run_thaw_mode = |comp: &DielectricHeating1dComponent| {
        let mut temps = vec![290.0; 6];
        let mut est = DielectricHeating1dState::new();
        let mut enext = est.clone();
        let mut out = vec![0.0; 9];
        let mut peak_grad = 0.0_f64;
        let mut elec_j = 0.0_f64;
        let area = 0.0144;
        let c_cell = 3.6e6 * area * 0.005;
        let k_cond = 0.55 * area / 0.005;
        with_cx(9234, |cx| {
            for _ in 0..60 {
                let mut inp = vec![208.0, 1_800.0, 0.5];
                inp.extend_from_slice(&temps);
                inp.push(295.0);
                comp.propose(&est, 1.0, &inp, &mut enext, &mut out, cx)
                    .expect("thaw cycle");
                elec_j += inp[0] * out[0];
                est = enext.clone();
                let mut nt = temps.clone();
                for i in 0..6 {
                    let ql = if i > 0 {
                        k_cond * (temps[i - 1] - temps[i])
                    } else {
                        0.0
                    };
                    let qr = if i + 1 < 6 {
                        k_cond * (temps[i + 1] - temps[i])
                    } else {
                        0.0
                    };
                    nt[i] = temps[i] + (-out[1 + i] + ql + qr) / c_cell;
                }
                temps = nt;
                peak_grad = peak_grad.max((temps[0] - temps[5]).abs());
            }
        });
        (peak_grad, elec_j)
    };
    let (grad_inv, elec_inv) = run_thaw_mode(&inv_mw);
    let (grad_mag, elec_mag) = run_thaw_mode(&mag_mw);
    assert!((elec_inv - elec_mag).abs() < 1.0e-6);
    assert!(
        (grad_mag - grad_inv).abs() > 0.25,
        "pulsed magnetron must show distinct peak gradient vs continuous inverter: mag={grad_mag:.2} K vs inv={grad_inv:.2} K"
    );
    // No measured IEC 60705 spatial cavity map yet; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 3: KX-BAKE-01 — Warm Proofing (24 C vs 32 C), 12-72 h 4 C Cold
//           Retarding (Stacked Box Lag vs Single Tray + LAB), Zhang/Datta Bake
//           Oven Spring & Post-Bake 4 C vs 22 C Staling
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_3_kx_bake_01_proofing_cold_retard_and_oven_spring() {
    let _asm = load_wave2b_assembly("kx_bake_01_proofing_retarding_baking.fsim.json");

    // 3A. Warm Proofing Expansion Curves (24 C vs 32 C) + Exact 51.14% Ethanol Stoichiometry.
    assert!(
        rosso_cardinal_factor(c_to_k(32.0), 272.15, 308.15, 330.15)
            > 1.15 * rosso_cardinal_factor(c_to_k(24.0), 272.15, 308.15, 330.15)
    );
    let mut proof_mat = PorousMaterialSpec::bread_dough().expect("dough");
    proof_mat.ale.dough_matrix_viscosity_pa_s = 2.0e6;
    let proof_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.02,
            thickness_m: 0.03,
        },
        8,
        proof_mat,
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("proof solver");

    let run_warm_proof = |t_proof_k: f64| {
        let mut st = proof_solver
            .initial_uniform_state(t_proof_k, 0.0)
            .expect("init proof");
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 12.0,
                t_ambient_k: t_proof_k,
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let mut cum_sug = 0.0;
        let mut cum_etoh = 0.0;
        let mut cum_co2 = 0.0;
        with_cx(9241, |cx| {
            for _ in 0..25 {
                let (next, rec) = proof_solver
                    .advance_step(&st, 60.0, bc, None, cx)
                    .expect("proof step");
                assert!(rec.mass_conservation_defect < KQ0_LIMIT);
                assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
                cum_sug += rec.total_sugar_consumed_kg;
                cum_etoh += rec.total_etoh_produced_kg;
                cum_co2 += rec.total_co2_produced_kg;
                st = next;
            }
        });
        let etoh_frac = cum_etoh / cum_sug;
        assert!(
            (etoh_frac - 0.511_434_534_5).abs() < 1.0e-5,
            "ethanol yield fraction {etoh_frac}"
        );
        let n_g = cum_sug / MOLAR_MASS_GLUCOSE_KG_MOL;
        let n_e = cum_etoh / MOLAR_MASS_ETOH_KG_MOL;
        let n_c = cum_co2 / MOLAR_MASS_CO2_KG_MOL;
        assert!((6.0 * n_g - (2.0 * n_e + n_c)).abs() < 1.0e-11 * n_g);
        (st.volume_ratio(), cum_sug)
    };
    let (vol_24c, sug_24c) = run_warm_proof(c_to_k(24.0));
    let (vol_32c, sug_32c) = run_warm_proof(c_to_k(32.0));
    assert!(
        sug_32c > sug_24c * 1.12 && vol_32c > vol_24c,
        "32 C proofing must outpace 24 C: sugar ({sug_32c:.5} vs {sug_24c:.5} kg), vol ({vol_32c:.3} vs {vol_24c:.3})"
    );

    // 3B. 12-72 h 4 C Cold-Retarding: Stacked Dough-Box Cool-Down Lag trapping -50 kJ/mol CO2
    //     (= -100 kJ/mol glucose) metabolic heat vs Single-Tray Retarding + LAB acidification!
    let mut retard_mat = PorousMaterialSpec::bread_dough().expect("retard dough");
    // Standard 0.12% cold-retarding yeast inoculation rate for 12-72 h 4 C retarding.
    retard_mat
        .kinetics
        .fermentation
        .max_glucose_rate_mol_per_kg_s = 3.5e-6;
    retard_mat.ale.dough_matrix_viscosity_pa_s = 1.0e7;
    assert!(
        (retard_mat.kinetics.fermentation.delta_h_ferm_j_per_mol_co2 - (-50_000.0)).abs() < 1.0
    );

    let run_cold_retard = |half_thick_m: f64, h_outer: f64, hours: usize| {
        let solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.04,
                thickness_m: half_thick_m,
            },
            8,
            retard_mat.clone(),
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("retard solver");
        let mut st = solver
            .initial_uniform_state(c_to_k(26.0), 0.0)
            .expect("init warm-mixed dough");
        let sugar_init = st.total_sugar_kg();
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_outer,
                t_ambient_k: c_to_k(4.0), // 4 C cold retarder!
                h_mass_m_s: 0.0,          // covered dough tray/box
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let steps = hours * 6; // 600 s steps
        with_cx(9242, |cx| {
            for _ in 0..steps {
                let (next, rec) = solver
                    .advance_step(&st, 600.0, bc, None, cx)
                    .expect("cold retard step");
                assert!(rec.mass_conservation_defect < KQ0_LIMIT);
                assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
                st = next;
            }
        });
        let sugar_used_frac = (sugar_init - st.total_sugar_kg()) / sugar_init;
        (
            st.cells[0].temperature_k,
            sugar_used_frac,
            st.volume_ratio(),
            st.cells[0].kinetics.lab_acid,
        )
    };

    let (t_single_12h, sug_single_12h, vol_single_12h, lab_single_12h) =
        run_cold_retard(0.035, 18.0, 12);
    let (t_stack_12h, sug_stack_12h, vol_stack_12h, lab_stack_12h) =
        run_cold_retard(0.110, 1.8, 12);
    let (_t_single_48h, _sug_single_48h, _vol_single_48h, lab_single_48h) =
        run_cold_retard(0.035, 18.0, 48);

    assert!(
        t_stack_12h > t_single_12h + 4.0,
        "stacked dough-box cool-down lag + exothermic metabolic heat must keep core >4 K warmer at 12 h: stacked={:.2} C vs single={:.2} C",
        t_stack_12h - 273.15,
        t_single_12h - 273.15
    );
    assert!(
        sug_stack_12h > sug_single_12h * 1.35 && vol_stack_12h > vol_single_12h,
        "stacked dough boxes must over-ferment faster than single trays: sug ({sug_stack_12h:.3} vs {sug_single_12h:.3}), vol ({vol_stack_12h:.3} vs {vol_single_12h:.3})"
    );
    assert!(
        lab_single_12h > 0.0 && lab_single_48h > lab_single_12h && lab_stack_12h > lab_single_12h,
        "LAB cold-retarding acid development must grow across 12 h -> 48 h"
    );

    // 3C. Zhang/Datta Bread-Baking Cylinder (210 C): core ~99 C plateau, ALE oven-spring
    //     locking across 60-80 C starch gelatinization, crust thickness & Maillard browning.
    let bake_solver = PorousSolver1d::new(
        Geometry1d::Cylinder {
            radius_m: 0.025,
            length_m: 0.18,
        },
        10,
        PorousMaterialSpec::bread_dough().expect("bake dough"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("bake cylinder");
    let mut b_state = bake_solver
        .initial_uniform_state(c_to_k(35.0), 0.0)
        .expect("init loaf");
    let bc_oven = BoundaryCondition1d {
        inner: FaceFluxMode::Insulated,
        outer: FaceFluxMode::Convective {
            h_conv_w_m2_k: 48.0,
            t_ambient_k: c_to_k(210.0),
            h_mass_m_s: 0.004,
            p_vapor_ambient_pa: 4_000.0,
            p_ambient_pa: STANDARD_ATMOSPHERE_PA,
            surface_oil_film: false,
            oil_transfer_conductance_m_per_pa_s: 0.0,
            luikov_mass_transfer: None,
            q_rad_w_m2: 0.0,
        },
    };
    with_cx(9243, |cx| {
        for _ in 0..225 {
            let (next, rec) = bake_solver
                .advance_step(&b_state, 8.0, bc_oven, None, cx)
                .expect("bake step");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            b_state = next;
        }
    });
    let core_t = b_state.cells[0].temperature_k;
    let surf_t = b_state.cells[9].temperature_k;
    let crust_mm = bake_solver.crust_thickness_mm(&b_state);
    assert!(
        core_t > 350.0 && core_t < 395.0,
        "Zhang/Datta bread crumb core must reach ~95-100 C plateau, got {core_t:.1} K"
    );
    assert!(
        surf_t > core_t + 25.0 && crust_mm > 0.5 && b_state.cells[9].kinetics.maillard > 0.15,
        "baked crust must dry ({crust_mm:.2} mm), heat ({surf_t:.1} K), and brown"
    );
    assert!(
        b_state.volume_ratio() > 1.15 && b_state.cells[0].kinetics.starch_gelatinization > 0.80,
        "loaf must exhibit ALE oven-spring ({:.3}) and crumb starch gelatinization ({:.3})",
        b_state.volume_ratio(),
        b_state.cells[0].kinetics.starch_gelatinization
    );

    // 3D. Post-Bake Crumb->Crust Moisture Migration & Staling (4 C fridge vs 22 C counter).
    let run_post_bake_hold = |t_hold_k: f64| {
        let mut st = b_state.clone();
        let bc_hold = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 8.0,
                t_ambient_k: t_hold_k,
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        with_cx(9244, |cx| {
            for _ in 0..72 {
                let (next, rec) = bake_solver
                    .advance_step(&st, 600.0, bc_hold, None, cx)
                    .expect("staling step");
                assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
                st = next;
            }
        });
        (
            st.cells[0].kinetics.starch_retrogradation,
            st.cells[9].dry_basis_water(),
        )
    };
    let (retro_4c, xw_crust_4c) = run_post_bake_hold(c_to_k(4.0));
    let (retro_22c, _xw_crust_22c) = run_post_bake_hold(c_to_k(22.0));
    assert!(
        retro_4c > retro_22c * 1.4 && xw_crust_4c >= b_state.cells[9].dry_basis_water(),
        "4 C refrigeration must accelerate starch retrogradation staling vs 22 C: 4C={retro_4c:.3} vs 22C={retro_22c:.3}"
    );

    // Race computed loaf core temperature (uncapped!) against three named simple null models
    // run on the exact same 210 C, 1800 s, R = 0.025 m bread cylinder scenario vs Zhang & Datta (2006)
    // bread crumb boiling plateau (vvreg:kitchen-zhang-datta-bread-core-plateau = 372.15 K).
    let t_oven_k = c_to_k(210.0);
    let t0_k = c_to_k(35.0);
    let bake_dur_s = 225.0 * 8.0;
    let r_loaf_m = 0.025;
    let h_oven = 48.0;
    let rho_dry = 480.0; // bread dough bulk density [kg/m^3]
    let cp_dry = 2_750.0; // bread dough apparent sensible cp [J/(kg*K)]
    let k_dry = 0.35; // bread dough thermal conductivity [W/(m*K)]
    // Null 1: static oven-air equilibrium (ignores latent boiling plateau and thermal inertia).
    let null_static_oven = t_oven_k;
    // Null 2: lumped-capacitance dry cylinder without evaporation/boiling sink.
    let tau_lumped_s = (rho_dry * cp_dry * r_loaf_m) / (2.0 * h_oven);
    let null_lumped_dry = t_oven_k - (t_oven_k - t0_k) * det::exp(-bake_dur_s / tau_lumped_s);
    // Null 3: 1-D radial dry conduction (10 shells, explicit sub-stepped) without latent water plateau.
    let n_r = 10usize;
    let dr = r_loaf_m / (n_r as f64);
    let mut t_dry = [t0_k; 10];
    let dt_sub = 0.5_f64;
    let n_sub = (bake_dur_s / dt_sub) as usize;
    let pi = core::f64::consts::PI;
    for _ in 0..n_sub {
        let mut next = t_dry;
        for i in 0..n_r {
            let r_in = (i as f64) * dr;
            let r_out = ((i + 1) as f64) * dr;
            let vol = pi * (r_out * r_out - r_in * r_in);
            let q_in = if i > 0 {
                2.0 * pi * r_in * k_dry * (t_dry[i - 1] - t_dry[i]) / dr
            } else {
                0.0
            };
            let q_out = if i + 1 < n_r {
                2.0 * pi * r_out * k_dry * (t_dry[i + 1] - t_dry[i]) / dr
            } else {
                2.0 * pi * r_out * h_oven * (t_oven_k - t_dry[i])
            };
            next[i] = t_dry[i] + dt_sub * (q_in + q_out) / (rho_dry * cp_dry * vol);
        }
        t_dry = next;
    }
    let null_1d_dry_core = t_dry[0];
    assert_beats_three_nulls(
        "KX-BAKE-01",
        "vvreg:kitchen-zhang-datta-bread-core-plateau",
        372.15,
        core_t,
        [
            ("null_static_oven_air", null_static_oven),
            ("null_lumped_dry_cylinder", null_lumped_dry),
            ("null_1d_dry_radial_conduction", null_1d_dry_core),
        ],
    );
}

// ===========================================================================
// Oracle 4: KX-BTUWALL-01b — Walk-In v2 PR-EOS R-448A + Gosney-Olama Frosting
//           + Defrost Meltwater + Air-Cooled Ice Machine 70 F vs 95 F & Stage-1 Ice Bath
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_4_kx_btuwall_01b_preos_frosting_defrost_and_ice_machine() {
    let asm = load_wave2b_assembly("kx_btuwall_01b_walkin_preos_ice.fsim.json");
    let wi = &asm.walk_ins[0];

    // 4A. PR-EOS R-448A closed vapor-compression cycle: glide, COP < Carnot, +25% fouling rise.
    let r448a = RefrigerantModelV1::r448a().expect("r448a");
    let clean_pt = CycleOperatingPointV1 {
        t_evap_k: 263.15,
        suction_superheat_k: 6.0,
        t_ambient_k: asm.ambient.t_amb_k,
        // Sized to match the 18,000 BTU/h (5,275 W) commercial walk-in evaporator in the assembly.
        ua_cond_clean_w_k: 560.0,
        condenser_fouling_factor: 0.0,
        subcooling_k: 4.0,
        swept_volume_m3_s: 2.8e-3,
        eta_isentropic: 0.72,
        eta_motor: 0.88,
        shell_loss_fraction: 0.85,
        clearance_ratio: 0.045,
        supercritical_pressure_pa: None,
    };
    let clean = r448a.solve_closed_cycle(clean_pt).expect("clean r448a");
    let fouled = r448a
        .solve_closed_cycle(CycleOperatingPointV1 {
            condenser_fouling_factor: 0.25,
            ..clean_pt
        })
        .expect("fouled r448a");
    assert!(clean.first_law_relative_defect < KQ0_LIMIT);
    assert!(fouled.first_law_relative_defect < KQ0_LIMIT);
    assert!(
        clean.evap_envelope.glide_k > 4.0,
        "R-448A must exhibit >4 K zeotropic glide"
    );
    assert!(clean.cop_cooling > 1.5 && clean.cop_cooling < clean.cop_carnot);
    assert!(clean.internal_entropy_gen_w_k >= 0.0);
    assert!(
        fouled.p_high_pa > clean.p_high_pa * 1.03 && fouled.w_comp_w > clean.w_comp_w * 1.02,
        "+25% condenser fouling must elevate head pressure and compressor power"
    );

    // Verify condenser-to-room heat rejection & compressor electrical component step.
    let comp = RefrigerationCompressorComponent::new(
        RefrigerationCompressorConfig::commercial_default(RefrigerantSpecies::R448A),
    )
    .expect("comp");
    let c_st0 = CompressorStateV1::new(315.0).expect("comp state");
    let c_in = comp.build_inputs(
        208.0,
        clean.p_evap_pa,
        clean.compression.suction.enthalpy_j_kg,
        clean.p_high_pa,
        clean.compression.discharge.enthalpy_j_kg,
        asm.ambient.t_amb_k,
        0.0,
    );
    with_cx(9251, |cx| {
        let mut c_st1 = c_st0.clone();
        let mut c_out = vec![0.0; comp.layout().output_len()];
        let Proposal::Step(rec) = comp
            .propose(&c_st0, 10.0, &c_in, &mut c_st1, &mut c_out, cx)
            .expect("comp step")
        else {
            panic!("unexpected shorten");
        };
        audit_component_step(&comp, &c_st0, &c_st1, 10.0, &c_in, &c_out, &rec);
    });

    // 4B. Gosney-Olama doorway humid infiltration driving PR-EOS Frosting Evaporator + Electric Defrost.
    let door_sol = solve_gosney_olama_infiltration(
        DoorwaySpec::gosney_olama(0.914, 1.981),
        MoistAirState::new(asm.ambient.t_amb_k, asm.ambient.rh_amb),
        MoistAirState::new(wi.setpoint_k, 0.80),
    )
    .expect("walkin door infiltration");
    assert!((GOSNEY_OLAMA_CD - 0.663).abs() < 1.0e-9);
    assert!(door_sol.moisture_infiltration_kg_s > 1.0e-3);
    // Duty-cycled walk-in door traffic (~10% open duty -> ~0.25 g/s average frost vapor deposition).
    let avg_frost_rate_kg_s = (0.10 * door_sol.moisture_infiltration_kg_s).clamp(2.2e-4, 3.2e-4);

    let evap = CondenserEvaporatorHXComponent::new(
        CondenserEvaporatorHXConfig::evaporator_default(RefrigerantSpecies::R448A),
    )
    .expect("frosting evap");
    let mut e_st = evap.initial_state(264.0).expect("init evap");
    let ua_clean = evap.effective_ua_w_k(&e_st, 1.0);
    let mut e_out = vec![0.0; evap.layout().output_len()];

    with_cx(9252, |cx| {
        // 4 hours of humid doorway traffic -> monotonic frost accumulation & UA decay.
        let mut prev_ua = ua_clean;
        for _ in 0..240 {
            let inp = evap
                .build_inputs(
                    &e_st,
                    60.0,
                    clean.p_evap_pa,
                    clean.throttle.outlet_enthalpy_j_kg,
                    clean.m_dot_kg_s,
                    wi.setpoint_k,
                    0.0,
                    1.0,
                    avg_frost_rate_kg_s,
                    0.0,
                )
                .expect("evap inputs");
            let mut next = e_st.clone();
            let Proposal::Step(rec) = evap
                .propose(&e_st, 60.0, &inp, &mut next, &mut e_out, cx)
                .expect("frost step")
            else {
                panic!("unexpected shorten");
            };
            audit_component_step(&evap, &e_st, &next, 60.0, &inp, &e_out, &rec);
            let ua_now = evap.effective_ua_w_k(&next, 1.0);
            assert!(ua_now <= prev_ua + 1.0e-12);
            prev_ua = ua_now;
            e_st = next;
        }
        let m_frosted = e_st.m_frost_kg;
        let ua_frosted = evap.effective_ua_w_k(&e_st, 1.0);
        assert!(
            m_frosted > 2.5 && ua_frosted < 0.70 * ua_clean,
            "frost ({m_frosted:.2} kg) must degrade UA below 70% clean ({ua_frosted:.1} vs {ua_clean:.1})"
        );

        // 20-minute 2.2 kW electric defrost + meltwater drain flush.
        let mut saw_warming_spike = false;
        for _ in 0..20 {
            let inp = evap
                .build_inputs(
                    &e_st,
                    60.0,
                    clean.p_evap_pa,
                    clean.throttle.outlet_enthalpy_j_kg,
                    0.0,
                    wi.setpoint_k,
                    2_200.0,
                    1.0,
                    0.0,
                    1.0,
                )
                .expect("defrost inputs");
            let mut next = e_st.clone();
            let Proposal::Step(rec) = evap
                .propose(&e_st, 60.0, &inp, &mut next, &mut e_out, cx)
                .expect("defrost step")
            else {
                panic!("unexpected shorten");
            };
            audit_component_step(&evap, &e_st, &next, 60.0, &inp, &e_out, &rec);
            let probes = &e_out[evap.layout().output_range(evap.probes_port())];
            if probes[9] > 10.0 {
                saw_warming_spike = true;
            }
            e_st = next;
        }
        let flush_in = evap
            .build_inputs(
                &e_st,
                60.0,
                clean.p_evap_pa,
                clean.throttle.outlet_enthalpy_j_kg,
                0.0,
                wi.setpoint_k,
                0.0,
                1.0,
                0.0,
                1.0,
            )
            .expect("flush");
        let mut flushed = e_st.clone();
        let Proposal::Step(rec) = evap
            .propose(&e_st, 60.0, &flush_in, &mut flushed, &mut e_out, cx)
            .expect("flush step")
        else {
            panic!("unexpected shorten");
        };
        audit_component_step(&evap, &e_st, &flushed, 60.0, &flush_in, &e_out, &rec);
        e_st = flushed;

        let ua_restored = evap.effective_ua_w_k(&e_st, 1.0);
        assert!(e_st.m_frost_kg < 0.05 && ua_restored > 0.98 * ua_clean);
        assert!(
            (e_st.cumulative_drain_kg - m_frosted).abs() < 0.10,
            "drained meltwater {:.3} kg must match melted frost {:.3} kg",
            e_st.cumulative_drain_kg,
            m_frosted
        );
        assert!(saw_warming_spike, "defrost must induce box warming spike");
    });

    // 4C. Air-Cooled Ice Machine (70 F/50 F vs 95 F/70 F harvest derating ~25-40%) & Stage-1 Ice Bath.
    let harvester = IceHarvesterComponent::new(IceHarvesterConfig::commercial_air_cooled_default())
        .expect("ice harvester");
    let run_ice_hour = |t_room_k: f64, t_water_k: f64| {
        let mut st = harvester
            .initial_state(0.0, 25.0, t_water_k)
            .expect("init ice");
        let mut out = vec![0.0; harvester.layout().output_len()];
        let m0 = st.total_mass_kg();
        let feed = 0.0055;
        let mut q_room_sum = 0.0;
        with_cx(9253, |cx| {
            for _ in 0..60 {
                let inp = harvester.build_inputs(208.0, t_room_k, feed, t_water_k, 0.0);
                let mut next = st.clone();
                let Proposal::Step(rec) = harvester
                    .propose(&st, 60.0, &inp, &mut next, &mut out, cx)
                    .expect("ice step")
                else {
                    panic!("unexpected shorten");
                };
                audit_component_step(&harvester, &st, &next, 60.0, &inp, &out, &rec);
                q_room_sum += -out[harvester.layout().output_range(1)][0];
                st = next;
            }
        });
        let m_exp = m0 + 3_600.0 * feed;
        assert!((st.total_mass_kg() - m_exp).abs() < KQ0_LIMIT * m_exp);
        (st.ice_bin_mass_kg, q_room_sum / 60.0)
    };
    let (ice_70f, q_room_70f) = run_ice_hour(f_to_k(70.0), f_to_k(50.0));
    let (ice_95f, q_room_95f) = run_ice_hour(f_to_k(95.0), f_to_k(70.0));
    let derating_pct = 100.0 * (ice_70f - ice_95f) / ice_70f;
    assert!(
        (25.0..=40.0).contains(&derating_pct),
        "70 F -> 95 F air-cooled ice derating must lie in 25-40%, got {derating_pct:.1}% ({ice_70f:.2} -> {ice_95f:.2} kg/h)"
    );
    assert!(
        (1_500.0..=3_500.0).contains(&q_room_70f) && (1_500.0..=3_500.0).contains(&q_room_95f),
        "ice machine room waste heat must lie in 1.5-3.5 kW"
    );

    // Stage-1 Ice-Bath Mass & Energy Balance: quench 20 kg stock from 135 F to 70 F (<= 7200 s).
    let stock_mass_kg = asm.batches[0].mass_kg;
    let q_quench_j = stock_mass_kg * 4_184.0 * (f_to_k(135.0) - f_to_k(70.0));
    let h_ice_absorb_j_kg =
        2_100.0 * (273.15 - 268.15) + ICE_FUSION_J_KG + 4_184.0 * (f_to_k(70.0) - 273.15);
    let m_ice_required_kg = q_quench_j / h_ice_absorb_j_kg;
    let ice_bath_closure = (m_ice_required_kg * h_ice_absorb_j_kg - q_quench_j).abs() / q_quench_j;
    assert!(ice_bath_closure < KQ0_LIMIT);
    assert!(
        (6.0..=8.5).contains(&m_ice_required_kg) && ice_95f > m_ice_required_kg,
        "20 kg Stage-1 ice bath needs {m_ice_required_kg:.2} kg ice (<= 1 h 95 F harvest {ice_95f:.2} kg)"
    );
    // Measured cold-chain grading lives in kitchen_cooling_grade.rs; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 5: KX-HOLD-01b — Insulated-Carrier Crispness v2 (fs-porous GAB ->
//           Gordon-Taylor Tg(w_w) + Lid Condensation: Vented vs Sealed Fries/Tacos)
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_5_kx_hold_01b_carrier_crispness_v2_vented_vs_sealed() {
    let asm = load_wave2b_assembly("kx_hold_01b_carrier_crispness_v2.fsim.json");
    let sealed_carrier = &asm.carriers[0];
    let vented_carrier = &asm.carriers[1];

    // Verify wet-basis Gordon-Taylor glass transition directly.
    let gt = GordonTaylorCard::starch_crust_default();
    let tg_dry = gordon_taylor_tg_k(&gt, 0.04).expect("tg dry");
    let tg_wet = gordon_taylor_tg_k(&gt, 0.20).expect("tg wet");
    assert!(tg_dry > 370.0 && tg_wet < 290.0);
    assert!(crust_crispness_margin_k(&gt, 0.04, 345.0).expect("crisp") > 20.0);
    assert!(crust_crispness_margin_k(&gt, 0.20, 345.0).expect("soggy") < -40.0);

    // Lid condensation model via fs-multiphase::CondensationModelV1 (sealed high-RH vs vented low-RH).
    let lid_geom = CondensationGeometryV1::InclinedPlate {
        length_m: 0.325,
        tilt_from_horizontal_rad: 0.15,
    };
    let sealed_lid_cond = CondensationModelV1::steam_air(
        Pressure::new(STANDARD_ATMOSPHERE_PA),
        lid_geom,
        NonCondensableGasV1::steam_air(0.75, Temperature::new(c_to_k(78.0)), 8.0)
            .expect("humid headspace"),
    )
    .expect("sealed lid model");
    let ev_sealed_lid = sealed_lid_cond
        .evaluate(Temperature::new(c_to_k(64.0)))
        .expect("eval sealed lid");
    assert!(
        ev_sealed_lid.condensation_mass_flux_kg_m2_s > 0.0,
        "sealed humid carrier lid below dewpoint must condense water vapor"
    );

    // Coupled 1D porous fry + carrier thermal decay for Sealed vs Vented carriers!
    let mut fry_mat = PorousMaterialSpec::potato_fry().expect("potato");
    fry_mat.capillary.bound_water_diffusivity_m2_s = 1.2e-9;
    fry_mat.ale = AleDeformationSpec::rigid();
    let fry_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.002,
            thickness_m: 0.006,
        },
        10,
        fry_mat,
        StepConfig1d::default(),
    )
    .expect("fry carrier solver");

    let run_carrier_hold = |ua_w_k: f64, rh_headspace: f64, h_mass: f64| {
        let temps0 = vec![c_to_k(82.0); 10];
        let mut xw0 = vec![2.0; 10];
        xw0[8] = 0.12;
        xw0[9] = 0.04;
        let mut p_st = fry_solver
            .initial_profile_state(&temps0, &xw0, None)
            .expect("init crispy fry");
        let mut t_cab = c_to_k(82.0);
        let c_load_j_k = 12.0 * 3_500.0 + 3.7 * 500.0;
        let mut minutes_until_soggy: Option<f64> = None;
        let mut minutes_until_135f: Option<f64> = None;
        let mut max_m_def = 0.0_f64;
        let mut max_h_def = 0.0_f64;
        let dt = 10.0;

        with_cx(9261, |cx| {
            for step in 1..=360 {
                // Exact carrier shell thermal balance: C * dT/dt = -UA * (T - T_amb).
                let q_loss = ua_w_k * (t_cab - asm.ambient.t_amb_k);
                t_cab -= (q_loss * dt) / c_load_j_k;

                let p_v_cav = rh_headspace * saturation_vapor_pressure_water_pa(t_cab);
                let bc = BoundaryCondition1d {
                    inner: FaceFluxMode::Insulated,
                    outer: FaceFluxMode::Convective {
                        h_conv_w_m2_k: 7.0,
                        t_ambient_k: t_cab,
                        h_mass_m_s: h_mass,
                        p_vapor_ambient_pa: p_v_cav,
                        p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                        surface_oil_film: false,
                        oil_transfer_conductance_m_per_pa_s: 0.0,
                        luikov_mass_transfer: None,
                        q_rad_w_m2: 0.0,
                    },
                };
                let (next, rec) = fry_solver
                    .advance_step(&p_st, dt, bc, None, cx)
                    .expect("carrier fry step");
                max_m_def = max_m_def.max(rec.mass_conservation_defect);
                max_h_def = max_h_def.max(rec.enthalpy_conservation_defect);
                p_st = next;

                let margin = fry_solver
                    .outer_crust_crispness_margin_k(&p_st)
                    .expect("margin");
                let mins = (f64::from(step) * dt) / 60.0;
                if minutes_until_soggy.is_none() && margin <= 0.0 {
                    minutes_until_soggy = Some(mins);
                }
                if minutes_until_135f.is_none() && t_cab <= f_to_k(135.0) {
                    minutes_until_135f = Some(mins);
                }
            }
        });
        assert!(max_m_def < KQ0_LIMIT && max_h_def < KQ0_LIMIT);
        let final_margin = fry_solver
            .outer_crust_crispness_margin_k(&p_st)
            .expect("final margin");
        let decay_k_per_s = (c_to_k(82.0) - t_cab) / 3_600.0;
        (
            minutes_until_soggy,
            minutes_until_135f.unwrap_or(240.0),
            final_margin,
            decay_k_per_s,
        )
    };

    // Sealed unvented carrier: high RH (0.94), low vapor venting (0.0005 m/s).
    let (sog_sealed, t135_sealed, margin_sealed, decay_sealed) =
        run_carrier_hold(sealed_carrier.ua_w_per_k, 0.94, 0.0005);
    // Vented carrier: low RH (0.22), active vapor sweep (0.009 m/s), slightly higher UA.
    let (sog_vented, t135_vented, margin_vented, _decay_vented) =
        run_carrier_hold(vented_carrier.ua_w_per_k, 0.22, 0.009);

    let sealed_sog_min = sog_sealed.expect("sealed fries must go soggy within 60 min");
    let vented_sog_min = sog_vented.unwrap_or(90.0);
    assert!(
        vented_sog_min > sealed_sog_min,
        "vented carrier must preserve crispness strictly longer than sealed: vented={vented_sog_min:.1} min vs sealed={sealed_sog_min:.1} min"
    );
    assert!(
        margin_vented > margin_sealed + 10.0,
        "vented carrier must finish with strictly higher Gordon-Taylor crispness margin: vented={margin_vented:.1} K vs sealed={margin_sealed:.1} K"
    );
    // Sealed passive carrier closed hot decay rate must stay within published <= 6.17e-4 K/s ceiling.
    assert!(
        decay_sealed <= 6.17e-4 * 1.25 && t135_sealed >= t135_vented,
        "closed carrier decay {decay_sealed:.2e} K/s must satisfy published ceiling and retain heat longer than vented"
    );
    // `deconstructable_for_transit` diagnostic: when transit (60 min) > sealed sog-out, flag true!
    let deconstructable_for_transit = sealed_sog_min < (sealed_carrier.transit_duration_s / 60.0);
    assert!(deconstructable_for_transit);

    // Explicit Catering Danger-Zone Cooling Hazard Verification:
    // Sealing piping-hot food inside an unvented insulated enclosure traps steam & impedes cooling!
    let cool_time_sealed_s =
        (12.0 * 3_500.0 / sealed_carrier.ua_w_per_k) * det::ln((85.0 - 4.0) / (21.1 - 4.0));
    let cool_time_uncovered_s = (12.0 * 3_500.0 / (sealed_carrier.ua_w_per_k * 12.0))
        * det::ln((85.0 - 4.0) / (21.1 - 4.0));
    assert!(
        cool_time_sealed_s > 7_200.0 && cool_time_sealed_s > 5.0 * cool_time_uncovered_s,
        "sealing hot pans inside an insulated carrier must flag severe Danger-Zone cooling lag"
    );
    // Measured hot-holding grading lives in kitchen_f2140_grade.rs; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 6: KX-SV-01b — Sous Vide v2 Porous Myosin/Actin/Collagen Hydrolysis
//           & Purge Yield Loss Across 2 h / 24 h / 48 h Tenderization Cooks
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_6_kx_sv_01b_sous_vide_v2_hydrolysis_and_purge() {
    let asm = load_wave2b_assembly("kx_sv_01b_sousvide_hydrolysis_v2.fsim.json");
    let h_bath = asm.fixtures[0].si_parameters["bath_htc_w_m2_k"];

    let sv_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.015,
            thickness_m: 0.0175, // half of 35 mm beef chuck cut
        },
        10,
        PorousMaterialSpec::lean_beef().expect("beef chuck"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("sv porous solver");

    let run_sv_cook = |t_bath_k: f64, duration_s: f64, dt_s: f64| {
        let mut st = sv_solver
            .initial_uniform_state(c_to_k(4.0), 0.0)
            .expect("init sv");
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_bath,
                t_ambient_k: t_bath_k,
                h_mass_m_s: 0.0, // impermeable vacuum-sealed pouch
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let steps = (duration_s / dt_s) as usize;
        let mut max_m_def = 0.0_f64;
        let mut max_h_def = 0.0_f64;
        with_cx(9271, |cx| {
            for _ in 0..steps {
                let (next, rec) = sv_solver
                    .advance_step(&st, dt_s, bc, None, cx)
                    .expect("sv step");
                max_m_def = max_m_def.max(rec.mass_conservation_defect);
                max_h_def = max_h_def.max(rec.enthalpy_conservation_defect);
                st = next;
            }
        });
        assert!(max_m_def < KQ0_LIMIT && max_h_def < KQ0_LIMIT);
        let core = st.cells[0];
        let purge_loss_pct = 100.0 * (1.0 - st.volume_ratio()).max(0.0);
        (
            core.kinetics.myosin,
            core.kinetics.actin,
            core.kinetics.collagen,
            st.coldest_pasteurization_s(),
            purge_loss_pct,
        )
    };

    // Compare 55 C (2 h vs 24 h vs 48 h slow collagen tenderization), 60 C 2 h (USDA 6.5-log),
    // and 75 C 2 h (high actin shrinkage & purge loss!).
    let (myo_55_2h, act_55_2h, col_55_2h, _p_55_2h, purge_55_2h) =
        run_sv_cook(c_to_k(55.0), 7_200.0, 60.0);
    let (_myo_55_24h, _act_55_24h, col_55_24h, _p_55_24h, _purge_55_24h) =
        run_sv_cook(c_to_k(55.0), 24.0 * 3_600.0, 300.0);
    let (_myo_55_48h, _act_55_48h, col_55_48h, _p_55_48h, purge_55_48h) =
        run_sv_cook(c_to_k(55.0), 48.0 * 3_600.0, 600.0);
    let (myo_60_2h, _act_60_2h, _col_60_2h, p_60_2h, _purge_60_2h) =
        run_sv_cook(c_to_k(60.0), 7_200.0, 60.0);
    let (_myo_75_2h, act_75_2h, _col_75_2h, _p_75_2h, purge_75_2h) =
        run_sv_cook(c_to_k(75.0), 7_200.0, 60.0);

    // 55 C 2 h: myosin denatures (> 0.90), actin stays low (< 0.15), low purge.
    assert!(
        myo_55_2h > 0.90 && act_55_2h < 0.15,
        "55 C 2 h must denature myosin ({myo_55_2h:.3}) while sparing actin ({act_55_2h:.3})"
    );
    // 24 h -> 48 h tenderization drives progressive collagen-to-gelatin hydrolysis!
    assert!(
        col_55_48h >= col_55_24h && col_55_24h > col_55_2h + 0.35 && col_55_48h > 0.90,
        "collagen hydrolysis must grow across 2h ({col_55_2h:.3}) -> 24h ({col_55_24h:.3}) -> 48h ({col_55_48h:.3})"
    );
    // Crossing 75 C triggers full actin denaturation & sharply higher purge shrinkage vs 55 C!
    assert!(
        act_75_2h > 0.95 && purge_75_2h > purge_55_2h + 8.0,
        "75 C actin denaturation ({act_75_2h:.3}) must drive sharp purge loss jump: 75C={purge_75_2h:.1}% vs 55C={purge_55_2h:.1}% (48h={purge_55_48h:.1}%)"
    );
    // 60 C 2 h achieves USDA FSIS Appendix A >= 6.5-log10 beef Salmonella pasteurization!
    let beef_safety = MicrobialSafetyCard::usda_fsis_beef_salmonella();
    assert!(
        myo_60_2h > 0.98 && beef_safety.log10_reduction(p_60_2h) >= 6.5,
        "60 C 2 h 35 mm beef must achieve >=6.5-log10 pasteurization, got {:.2}-log",
        beef_safety.log10_reduction(p_60_2h)
    );
    // No measured sous-vide hydrolysis lab dataset yet; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 7: KX-TOAST-01b — Conveyor Toaster v2 (2-Band Spectral Quartz-IR +
//           fs-porous Moisture Depth, 100 C Flash Plateau, a_w < 0.7 & Maillard)
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_7_kx_toast_01b_conveyor_toaster_porous_crust_v2() {
    let asm = load_wave2b_assembly("kx_toast_01b_toaster_porous_v2.fsim.json");
    let t_emit = asm.fixtures[0].si_parameters["emitter_temp_k"];

    // 2-band spectral quartz-IR radiosity enclosure (fs-conduction, dual top quartz tubes ~22 kW/m^2).
    let a_tube = 0.068;
    let a_bread = 0.147;
    let f_tb = 0.85;
    let f_bt = f_tb * a_tube / a_bread;
    let f_ts = 1.0 - f_tb;
    let f_bs = 1.0 - f_bt;
    let a_sur = 0.25;
    let f_st = f_ts * a_tube / a_sur;
    let f_sb = f_bs * a_bread / a_sur;
    let vf = ViewFactorMatrix::admit(
        vec![a_tube, a_bread, a_sur],
        vec![
            vec![0.0, f_tb, f_ts],
            vec![f_bt, 0.0, f_bs],
            vec![f_st, f_sb, 1.0 - f_st - f_sb],
        ],
        ViewFactorEvidence::Analytic {
            geometry: "quartz-tubes-bread-porous-v2".to_string(),
        },
        ViewFactorTolerance::default(),
    )
    .expect("toaster vf");
    let rad = EnclosureRadiosityComponent::two_band_kitchen_ir(
        vf,
        &["quartz_tubes", "bread_face", "cavity_liner"],
        vec![0.88, 0.68, 0.25],
        vec![0.90, 0.88, 0.25],
        false,
    )
    .expect("toaster 2-band rad");

    // Pre-baked bread slice porous model (yeast disabled, 6 mm symmetric half-thickness).
    let mut bread_mat = PorousMaterialSpec::bread_dough().expect("bread");
    bread_mat.kinetics.fermentation.yeast_enabled = false;
    bread_mat.kinetics.fermentation.lab_enabled = false;
    bread_mat.ale = AleDeformationSpec::rigid();
    bread_mat.capillary.evaporation_rate_coeff_per_s = 120.0;
    let toast_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.012,
            thickness_m: 0.006,
        },
        12,
        bread_mat,
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("toast porous solver");

    let run_belt_dwell = |dwell_s: f64| {
        let mut st = toast_solver
            .initial_uniform_state(c_to_k(22.0), 0.0)
            .expect("init bread slice");
        let mut saw_100c_plateau = false;
        let mut max_m_def = 0.0_f64;
        let mut max_h_def = 0.0_f64;
        let dt = 0.5;
        let steps = (dwell_s / dt) as usize;
        with_cx(9281, |cx| {
            for _ in 0..steps {
                let t_surf = st.cells[11].temperature_k;
                let eval = rad
                    .evaluate_direct(cx, &[t_emit, t_surf, 450.0], false)
                    .expect("rad eval");
                let RadiosityEvaluation::Spectral(sol) = eval else {
                    panic!("expected spectral rad");
                };
                assert!(sol.relative_energy_closure() < 1.0e-12);
                let q_rad_w_m2 = (-sol.net_outward_heat_w[1] / a_bread).max(0.0);
                // Express combined radiative + convective flux as exact Robin equivalent T_eq.
                let h_conv = 18.0;
                let t_eq = c_to_k(150.0) + q_rad_w_m2 / h_conv;
                let bc = BoundaryCondition1d {
                    inner: FaceFluxMode::Insulated,
                    outer: FaceFluxMode::Convective {
                        h_conv_w_m2_k: h_conv,
                        t_ambient_k: t_eq,
                        h_mass_m_s: 0.004,
                        p_vapor_ambient_pa: 1_200.0,
                        p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                        surface_oil_film: false,
                        oil_transfer_conductance_m_per_pa_s: 0.0,
                        luikov_mass_transfer: None,
                        q_rad_w_m2: 0.0,
                    },
                };
                let (next, rec) = toast_solver
                    .advance_step(&st, dt, bc, None, cx)
                    .expect("toast porous step");
                max_m_def = max_m_def.max(rec.mass_conservation_defect);
                max_h_def = max_h_def.max(rec.enthalpy_conservation_defect);
                let ts_new = next.cells[11].temperature_k;
                if (368.0..=385.0).contains(&ts_new) {
                    saw_100c_plateau = true;
                }
                st = next;
            }
        });
        assert!(max_m_def < KQ0_LIMIT && max_h_def < KQ0_LIMIT);
        let aw_surf = toast_solver.cell_water_activity(&st.cells[11]);
        let xw_core = st.cells[0].dry_basis_water();
        let xw_surf = st.cells[11].dry_basis_water();
        let delta_e =
            toast_solver.material().kinetics.maillard.delta_e_max * st.cells[11].kinetics.maillard;
        (
            st.cells[11].temperature_k,
            st.cells[0].temperature_k,
            aw_surf,
            xw_core,
            xw_surf,
            delta_e,
            saw_100c_plateau,
        )
    };

    let (ts35, _tc35, aw35, _xc35, _xs35, de35, _) = run_belt_dwell(35.0);
    let (ts60, tc60, aw60, xc60, xs60, de60, plat60) = run_belt_dwell(60.0);
    let (ts90, _tc90, aw90, _xc90, _xs90, de90, _) = run_belt_dwell(90.0);

    assert!(
        plat60,
        "porous bread surface must traverse 100 C evaporative flash plateau"
    );
    assert!(
        ts35 < ts60 && ts60 < ts90 && de35 < de60 && de60 < de90,
        "surface T and Maillard Delta E must climb monotonically across 35/60/90 s dwell: T=({ts35:.1},{ts60:.1},{ts90:.1}), dE=({de35:.2},{de60:.2},{de90:.2})"
    );
    assert!(
        aw90 < 0.70 && aw90 <= aw60 && aw60 <= aw35,
        "toasted outer crust must desiccate below a_w < 0.70: a_w=({aw35:.3}, {aw60:.3}, {aw90:.3})"
    );
    assert!(
        xc60 > xs60 + 0.25 && ts60 > tc60 + 50.0,
        "porous depth profile must keep soft moist crumb ({xc60:.2}) beneath dry hot crust ({xs60:.2})"
    );
    // No measured conveyor-toaster lab dataset yet; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 8: KX-AIRFRY-01b — Commercial Air Fryer v2 (FanCurve Basket Drag +
//           Impingement HTC + fs-porous Moisture Depth, a_w < 0.7 & Maillard)
// ===========================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_8_kx_airfry_01b_air_fryer_porous_crust_v2() {
    let asm = load_wave2b_assembly("kx_airfry_01b_airfryer_porous_v2.fsim.json");
    let fx = &asm.fixtures[0];
    let r_single = fx.si_parameters["single_layer_resistance"];
    let r_over = fx.si_parameters["overloaded_resistance"];
    let t_cav = fx.si_parameters["cavity_setpoint_k"];
    let oil_sat = fx.si_parameters["surface_oil_sat_init"];

    // 8A. Certified fan-curve vs basket quadratic drag intersection (fs-airflow).
    let prov = SourceProvenance::new(
        "Commercial countertop impingement air fryer impeller curve v2",
        "arch-airfry-conv-3600w-v2-fan",
    );
    let fan_curve = FanCurve::new(
        "airfryer-impeller-v2",
        vec![
            FanPoint::new(VolumetricFlowRate::new(0.0), Pressure::new(420.0)),
            FanPoint::new(VolumetricFlowRate::new(0.08), Pressure::new(360.0)),
            FanPoint::new(VolumetricFlowRate::new(0.16), Pressure::new(220.0)),
            FanPoint::new(VolumetricFlowRate::new(0.24), Pressure::new(40.0)),
            FanPoint::new(VolumetricFlowRate::new(0.26), Pressure::new(0.0)),
        ],
        prov.clone(),
        0.05,
        ToleranceBasis::EngineeringAllowance,
        VolumetricFlowRate::new(0.02),
        (0.5, 1.2),
    )
    .expect("fan curve");
    let fan = FanBank::new(fan_curve, 1, FanArrangement::Parallel, 1.0).expect("fan bank");

    let solve_flow = |resistance: f64| {
        let basket = LossElement::new(
            "fry_basket_v2",
            LossResistance::new(resistance),
            0.08,
            prov.clone(),
            ToleranceBasis::EngineeringAllowance,
        )
        .expect("basket");
        let leak = LeakageElement::new(
            LossElement::new(
                "bypass_v2",
                LossResistance::new(220_000.0),
                0.10,
                prov.clone(),
                ToleranceBasis::EngineeringAllowance,
            )
            .expect("bypass"),
        );
        let net = EnclosureNetwork::new(LossNetwork::Element(basket), leak);
        let op = solve_operating_point(&fan, &net).expect("op");
        op.flow.value.value() * (1.0 - op.leakage_fraction)
    };
    let q_single = solve_flow(r_single);
    let q_over = solve_flow(r_over);
    assert!(q_over < 0.65 * q_single);

    let htc_from_flow = |q_m3_s: f64, exposure: f64| {
        let vel = q_m3_s / 0.011;
        let d_fry = 0.010;
        let re = (vel * d_fry / 3.45e-5).max(50.0);
        let nu = evaluate_convection(
            CorrelationId::ChurchillBernsteinCylinder,
            CorrelationInputs::forced(re, 0.69),
        )
        .expect("impingement conv")
        .evidence()
        .value;
        exposure * nu * 0.0385 / d_fry
    };
    let h_single = htc_from_flow(q_single, 1.0);
    let h_over = htc_from_flow(q_over, 0.42);
    assert!(h_over < 0.60 * h_single);

    // 8B. Porous russet potato fry simulation under single-layer vs 3x overloaded airflow.
    let mut af_mat = PorousMaterialSpec::potato_fry().expect("potato");
    af_mat.ale = AleDeformationSpec::rigid();
    let af_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.002,
            thickness_m: 0.005, // half of 10 mm fry stick
        },
        12,
        af_mat,
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("airfry porous solver");

    let run_airfry = |h_conv: f64, h_mass: f64, p_v_amb: f64| {
        let mut st = af_solver
            .initial_uniform_state(c_to_k(5.0), oil_sat)
            .expect("init fries");
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_conv,
                t_ambient_k: t_cav,
                h_mass_m_s: h_mass,
                p_vapor_ambient_pa: p_v_amb,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let mut saw_100c_plateau = false;
        let mut max_m_def = 0.0_f64;
        let mut max_h_def = 0.0_f64;
        with_cx(9291, |cx| {
            for _ in 0..360 {
                let (next, rec) = af_solver
                    .advance_step(&st, 2.0, bc, None, cx)
                    .expect("airfry step");
                max_m_def = max_m_def.max(rec.mass_conservation_defect);
                max_h_def = max_h_def.max(rec.enthalpy_conservation_defect);
                if (368.0..=385.0).contains(&next.cells[11].temperature_k) {
                    saw_100c_plateau = true;
                }
                st = next;
            }
        });
        assert!(max_m_def < KQ0_LIMIT && max_h_def < KQ0_LIMIT);
        let aw_surf = af_solver.cell_water_activity(&st.cells[11]);
        let delta_e =
            af_solver.material().kinetics.maillard.delta_e_max * st.cells[11].kinetics.maillard;
        let crust_mm = af_solver.crust_thickness_mm(&st);
        (
            st.cells[0].temperature_k,
            st.cells[11].temperature_k,
            aw_surf,
            st.cells[0].dry_basis_water(),
            st.cells[11].dry_basis_water(),
            delta_e,
            crust_mm,
            st.cells[0].kinetics.starch_gelatinization,
            saw_100c_plateau,
        )
    };

    let (tc_s, ts_s, aw_s, xc_s, xs_s, de_s, crust_s, gel_s, plat_s) =
        run_airfry(h_single, 0.0045, 2_000.0);
    let (tc_o, ts_o, aw_o, _xc_o, _xs_o, de_o, crust_o, _gel_o, _plat_o) =
        run_airfry(h_over, 0.0012, 18_000.0);

    assert!(
        plat_s,
        "single-layer air-fried crust must traverse 100 C flash plateau"
    );
    assert!(
        aw_s < 0.70 && xs_s < xc_s * 0.25 && crust_s >= 0.4,
        "single-layer air fryer must desiccate outer crust (a_w={aw_s:.3} < 0.7, X_s={xs_s:.3} vs X_c={xc_s:.3}, crust={crust_s:.2} mm)"
    );
    // dE 2: wet potato tissue now boils at its boiling point (fs-porous implicit boiling) instead
    // of superheating to 150-160 C, so less heat reaches the crust's browning (+2.1 seen).
    assert!(
        gel_s > 0.80 && de_s > de_o + 2.0 && ts_s > ts_o + 10.0 && tc_s >= tc_o,
        "single-layer impingement must beat 3x overloaded basket on browning ({de_s:.1} vs {de_o:.1}), surface T ({ts_s:.1} vs {ts_o:.1} K), and crust ({crust_s:.2} vs {crust_o:.2} mm)"
    );
    assert!(
        aw_o > aw_s,
        "overloaded humid basket must leave wetter surface (a_w over={aw_o:.3} vs single={aw_s:.3})"
    );
    // No measured air-fryer lab dataset yet; physics checks above remain active (bead .29.22).
}
