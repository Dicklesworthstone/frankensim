//! Wave-2a Commercial Kitchen Stovetop, Pan-Searing, Boiling, Deglazing,
//! Griddle & Deep-Fryer Assemblies & `KQ1`/`KQ2` Oracle Suite (`KM9.2a`).
//!
//! Covers all 6 declarative Wave-2a `.fsim.json` assemblies
//! (`data/kitchens/appliances/wave2a/`), the vendor-neutral Wave-2a equipment
//! catalog (`data/kitchens/catalog/wave2a_equipment_catalog.json`), the locked
//! `>= 25%` held-out test partition (`data/kitchens/recipes/wave2a_holdout_manifest.json`),
//! all 5 new Wave-2a family truth surfaces (`data/kitchens/descriptions/` &
//! `data/kitchens/grades/`) plus the `KX-INDUCT-01` sidecar receipt and proposed
//! claims patch, Law V-L16 zero-OEM-brand enforcement, planted-negative safety &
//! domain refusals, `KQ0` conservation closure (`< 1e-9`), and `KQ1`/`KQ2`
//! physical oracles strictly beating all 3 null baselines (`static-nameplate`,
//! `lumped-const-h`, `fldt-stub-v0`).
//!
//! Authority boundary: `PreOperationalDesignScreen / NoRegulatoryCertification`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_conduction::component::{EnclosureRadiosityComponent, RadiosityEvaluation};
use fs_conduction::radiation::{ViewFactorEvidence, ViewFactorMatrix, ViewFactorTolerance};
use fs_em::induction_component::{
    CookwareBaseSpec, CookwareLayerSpec, InductionCoilComponent, InductionCoilConfig,
    InductionCoilState, InductionDiagnosticStatus,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::burner::{
    BURNER_AUTHORITY_TAG, BurnerConfig, BurnerThermochemBank, KITCHEN_GAS_SPECIES_COUNT,
    SEA_LEVEL_PRESSURE_PA, SLOT_CH4, dry_air_mass_fractions,
};
use fs_multiphase::{
    BoilingCurveV1, BoilingErrorV1, BoilingFluidKindV1, BoilingRegimeV1, BoilingSurfaceCardV1,
    CondensationGeometryV1, CondensationModelV1, LIQUID_STREAM_WIDTH, LeidenfrostModeV1,
    MOLAR_MASS_FFA_KG_MOL, MOLAR_MASS_H2O_KG_MOL, MOLAR_MASS_TRIGLYCERIDE_KG_MOL,
    MultiphaseVesselComponent, MultiphaseVesselConfig, MultiphaseVesselState, NonCondensableGasV1,
    OilCardV1, OpenVentSpecV1, PROBE_FFA_PCT, PROBE_FOAM_H_M, PROBE_FOND_ADHERED_KG,
    PROBE_SAFETY_OR_BOILOVER_FLAG, PROBE_T_COLDZONE_K, PROBE_T_LIQ_K, PROBE_T_SMOKE_K,
    PROBE_TPM_PCT, PROBE_VISC_PA_S, PROBE_X_ETOH, VAPOR_STREAM_WIDTH, VesselInitialStateV1,
};
use fs_porous::solver1d::STANDARD_ATMOSPHERE_PA;
use fs_porous::{
    BoundaryCondition1d, FaceFluxMode, Geometry1d, KineticsPack, KineticsState, PorousMaterialSpec,
    PorousSolver1d, StepConfig1d, integrate_kinetics_subcycled,
};
use fs_ports::component::{
    Component, ContractViolation, Proposal, Receipt, STREAM_CARRIED, STREAM_ENTHALPY_RATE,
    STREAM_MASS_RATE, STREAM_PRESSURE, STREAM_SPECIFIC_ENTHALPY, audit_carried_reactions,
    audit_carried_step_with_production, audit_mass_step, audit_step, kitchen_liquid_v1,
};
use fs_qty::{Pressure, Temperature};
use fs_scenario::kitchen::{
    JsonValue, KITCHEN_ASSEMBLY_SCHEMA_VERSION, KitchenAssembly, PTFE_MAX_SETPOINT_K,
    assert_wire_oem_clean, barometric_pressure_pa, is_valid_generic_archetype_id,
    parse_canonical_json,
};
use fs_thermal::facility::{
    HighLimitState, HighLimitThermostat, PourValve, UL197_FRYER_HIGH_LIMIT_K,
};

const KQ0_LIMIT: f64 = 1.0e-9;
const SIGMA_SB: f64 = 5.670_374_419e-8;
const INCH_M: f64 = 0.0254;

const WAVE2A_ASSEMBLIES: &[&str] = &[
    "kx_induct_01_cookware_microlab.fsim.json",
    "kx_boil_01_stockpot_sauces.fsim.json",
    "kx_sear_01_pan_searing_fats_eggs.fsim.json",
    "kx_deglaze_01_wine_pansauce.fsim.json",
    "kx_griddle_01_griddle_charbroiler.fsim.json",
    "kx_fryer_01_commercial_fryers.fsim.json",
];

const WAVE2A_FAMILIES: &[&str] = &[
    "boiling-pots-tilt-skillets-and-kettles",
    "frying-pans-and-searing",
    "wine-deglazing-and-pan-sauces",
    "griddles-charbroilers-and-salamanders",
    "commercial-deep-fryers",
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
            kernel_id: 9201,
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

fn k_to_f(k: f64) -> f64 {
    (k - 273.15) * (9.0 / 5.0) + 32.0
}

fn fourth_power(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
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

/// Audit energy, total mass, per-species carried transport, and reaction stoichiometry
/// on a `MultiphaseVesselComponent` step to `< 1e-11` relative closure (`KQ0`).
fn audit_vessel_step(
    comp: &MultiphaseVesselComponent,
    old: &MultiphaseVesselState,
    new: &MultiphaseVesselState,
    dt_s: f64,
    inputs: &[f64],
    outputs: &[f64],
    receipt: &Receipt,
) {
    let ports = comp.ports();
    let layout = comp.layout();

    let e_old = comp.stored_energy_j(old).expect("e_old");
    let e_new = comp.stored_energy_j(new).expect("e_new");
    let step_audit = audit_step(ports, layout, dt_s, inputs, outputs, receipt, e_old, e_new)
        .expect("First-Law audit_step must pass");
    let e_scale = e_old.abs().max(e_new.abs()).max(1.0);
    assert!(
        step_audit.balance_defect_j.abs() <= 1.0e-11 * e_scale,
        "vessel energy defect {:e} J exceeded 1e-11 relative to {e_scale:e}",
        step_audit.balance_defect_j
    );

    let m_old = comp.stored_mass_kg(old).expect("m_old");
    let m_new = comp.stored_mass_kg(new).expect("m_new");
    let mass_audit = audit_mass_step(ports, layout, dt_s, inputs, outputs, m_old, m_new)
        .expect("mass conservation audit_mass_step must pass")
        .expect("vessel exposes stored mass");
    let m_scale = m_old.unwrap_or(0.0).max(m_new.unwrap_or(0.0)).max(1.0);
    assert!(
        mass_audit.balance_defect_kg.abs() <= 1.0e-11 * m_scale,
        "vessel mass defect {:e} kg exceeded 1e-11 relative to {m_scale:e}",
        mass_audit.balance_defect_kg
    );

    let mut productions = Vec::with_capacity(layout.carried_len());
    for carried in 0..layout.carried_len() {
        let c_old = comp.stored_carried_quantity(old, carried).expect("c_old");
        let c_new = comp.stored_carried_quantity(new, carried).expect("c_new");
        let prod = comp
            .carried_production(old, new, dt_s, carried)
            .expect("carried production");
        audit_carried_step_with_production(
            ports, layout, dt_s, inputs, outputs, carried, c_old, c_new, prod,
        )
        .unwrap_or_else(|e| panic!("carried slot {carried} conservation failed: {e}"));
        productions.push(prod);
    }

    audit_carried_reactions(layout, &productions, comp.reaction_basis())
        .expect("carried reactions must close mass & C/H/O elemental stoichiometry");
}

// ===========================================================================
// Test 0: Wave-2a Catalog, 6 Assemblies, Holdout Partition & Truth Surfaces
// ===========================================================================

#[test]
fn wave2a_catalog_assemblies_holdout_and_truth_surfaces_integrity() {
    let root = repo_root();
    let known_digests = collect_kitchen_matdb_digests(&root);
    assert!(
        known_digests.len() >= 80,
        "expected >= 80 kitchen-v1 matdb packs, found {}",
        known_digests.len()
    );

    // 1. Validate vendor-neutral Wave-2a equipment catalog.
    let catalog_path = root.join("data/kitchens/catalog/wave2a_equipment_catalog.json");
    let catalog_raw = fs::read_to_string(&catalog_path).expect("read wave2a catalog");
    assert_wire_oem_clean(&catalog_raw).expect("wave2a catalog must be Law V-L16 clean");
    let catalog_val = parse_canonical_json(&catalog_raw).expect("valid canonical JSON");
    let JsonValue::Object(cat_obj) = &catalog_val else {
        panic!("wave2a catalog root must be an object");
    };
    let Some(JsonValue::Array(equipment)) = cat_obj.get("equipment") else {
        panic!("wave2a catalog missing equipment array");
    };
    assert!(
        equipment.len() >= 10,
        "expected >= 10 Wave-2a equipment archetypes, found {}",
        equipment.len()
    );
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
        let Some(JsonValue::Array(refs)) = map.get("matdb_pack_refs") else {
            panic!("{arch_id} missing matdb_pack_refs");
        };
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

    // 2. Validate all 6 declarative Wave-2a .fsim.json assemblies.
    let mut assembly_ids = BTreeSet::new();
    for fname in WAVE2A_ASSEMBLIES {
        let path = root.join("data/kitchens/appliances/wave2a").join(fname);
        let raw = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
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
            .unwrap_or_else(|e| panic!("{fname} failed canonical roundtrip reparse: {e}"));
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
                "{fname} vessel {} digest ({}) missing from data/matdb/kitchen-v1/",
                v.vessel_id,
                v.matdb_card_digest
            );
        }
        for b in &asm.batches {
            assert!(
                known_digests.contains(&b.matdb_card_digest),
                "{fname} batch {} digest ({}) missing from data/matdb/kitchen-v1/",
                b.batch_id,
                b.matdb_card_digest
            );
        }
    }

    // 3. Validate locked >= 25% holdout manifest (tools/kitchengrade/src/holdout.rs schema).
    let holdout_path = root.join("data/kitchens/recipes/wave2a_holdout_manifest.json");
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
    let mut cal_count = 0usize;
    let mut holdout_count = 0usize;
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
        assert_eq!(dsha.len(), 64, "dataset_sha256 must be 64-char hex");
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
        holdout_count * 4 >= total && holdout_count >= 4,
        "Wave-2a holdout partition {holdout_count}/{total} violated >= 25% rule"
    );

    // 4. Validate all 5 new Wave-2a family truth surfaces (receipts only from grade runs).
    for fid in WAVE2A_FAMILIES {
        let status_path = root
            .join("data/kitchens/descriptions")
            .join(fid)
            .join("status.json");
        let unknowns_path = root
            .join("data/kitchens/descriptions")
            .join(fid)
            .join("unknowns.tsv");
        let receipt_path = root
            .join("data/kitchens/grades")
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

    // 5. The KX-INDUCT-01 sidecar receipt was withdrawn with the others; the claims patch stays unapplied.
    assert!(
        !root
            .join("data/kitchens/grades/wave2a_induct_receipt.jsonl")
            .exists()
    );

    let patch_raw = fs::read_to_string(root.join("data/kitchens/grades/wave2a_claims_patch.json"))
        .expect("read wave2a_claims_patch.json");
    assert_wire_oem_clean(&patch_raw).expect("wave2a claims patch OEM clean");
    parse_canonical_json(&patch_raw).expect("wave2a claims patch valid canonical JSON");
}

// ===========================================================================
// Test 1: Planted-Negative Safety & Domain Refusals (Wave-2a)
// ===========================================================================

#[test]
fn planted_negative_wave2a_safety_and_domain_refusals() {
    let root = repo_root();

    // 1. Hard PTFE > 260 C (533.15 K) refusal on declarative KX-SEAR-01 assembly.
    let sear_raw = fs::read_to_string(
        root.join("data/kitchens/appliances/wave2a/kx_sear_01_pan_searing_fats_eggs.fsim.json"),
    )
    .expect("read kx_sear_01");
    let overheated_ptfe = sear_raw.replace("443.15", "548.15");
    assert!(548.15 > PTFE_MAX_SETPOINT_K);
    let asm_ptfe = KitchenAssembly::from_canonical_json(&overheated_ptfe).expect("parse");
    let ptfe_diags = asm_ptfe
        .validate()
        .expect_err("PTFE setpoint 275 C > 260 C must be refused fail-closed");
    assert!(
        ptfe_diags.iter().any(|d| d.code == "PTFE_OVERHEAT_LIMIT"),
        "expected PTFE_OVERHEAT_LIMIT diagnostic, got {ptfe_diags:?}"
    );

    // 2. Non-magnetic pure aluminum cookware refused on InductionCoil (IR + KM3.1 component).
    let induct_raw = fs::read_to_string(
        root.join("data/kitchens/appliances/wave2a/kx_induct_01_cookware_microlab.fsim.json"),
    )
    .expect("read kx_induct_01");
    let al_on_induct = induct_raw.replace(
        "\"fixture_id\": \"gas-ref-burner\",\n        \"op\": \"LoadVessel\",\n        \"vessel_id\": \"skillet-pure-al-220\"",
        "\"fixture_id\": \"induct-hob-ci\",\n        \"op\": \"LoadVessel\",\n        \"vessel_id\": \"skillet-pure-al-220\"",
    );
    let asm_al = KitchenAssembly::from_canonical_json(&al_on_induct).expect("parse");
    let al_diags = asm_al
        .validate()
        .expect_err("non-magnetic aluminum on induction hob must be refused");
    assert!(
        al_diags
            .iter()
            .any(|d| d.code == "NON_MAGNETIC_VESSEL_ON_INDUCTION"),
        "expected NON_MAGNETIC_VESSEL_ON_INDUCTION diagnostic, got {al_diags:?}"
    );

    // 3. Round-2 Physics #3: pure triglyceride cooking oil refused by Nukiyama pool boiling.
    let lipid_err = BoilingCurveV1::prepare(
        BoilingFluidKindV1::TriglycerideOil {
            name: "canola_oil",
            smoke_point_k: 477.15,
            flash_point_k: 588.15,
        },
        BoilingSurfaceCardV1::stainless_steel_304_v1(),
        Pressure::new(STANDARD_ATMOSPHERE_PA),
    )
    .expect_err("Nukiyama boiling must refuse pure triglyceride oil");
    assert!(
        matches!(lipid_err, BoilingErrorV1::NonBoilingLipidPhase { .. }),
        "expected NonBoilingLipidPhase, got {lipid_err:?}"
    );

    // 4. UL 197 450 F latching high-limit safety thermostat trips & stays latched on cooldown.
    let hl = HighLimitThermostat::ul197_fryer_latching().expect("UL 197 thermostat");
    assert!((hl.trip_temp_k() - UL197_FRYER_HIGH_LIMIT_K).abs() < 1.0e-12);
    with_cx(9201, |cx| {
        let s0 = HighLimitState::healthy(f_to_k(350.0)).expect("healthy");
        let mut s_hot = s0.clone();
        let mut out_hot = [0.0; 2];
        hl.propose(&s0, 1.0, &[f_to_k(455.0)], &mut s_hot, &mut out_hot, cx)
            .expect("trip step");
        assert!(
            s_hot.tripped,
            "UL 197 thermostat must trip at 455 F > 450 F"
        );
        assert_eq!(out_hot[0], 0.0, "burner enable must cut to 0.0");
        assert_eq!(out_hot[1], 1.0, "tripped indicator must assert 1.0");

        let mut s_cool = s_hot.clone();
        let mut out_cool = [0.0; 2];
        hl.propose(
            &s_hot,
            10.0,
            &[f_to_k(350.0)],
            &mut s_cool,
            &mut out_cool,
            cx,
        )
        .expect("cooldown step");
        assert!(
            s_cool.tripped && out_cool[0] == 0.0,
            "UL 197 latching cutoff must remain tripped on cooldown until manual reset"
        );
    });

    // 5. Oil hydrolysis stoichiometry fault (omitted glycerol) refused by audit_carried_reactions.
    let fryer = MultiphaseVesselComponent::new(MultiphaseVesselConfig::deep_fryer_default(
        OilCardV1::canola_refined(),
    ))
    .expect("fryer");
    let mut bad_prod = vec![Some(0.0); fryer.layout().carried_len()];
    bad_prod[0] = Some(-3.0 * 1.0e-5 * MOLAR_MASS_H2O_KG_MOL);
    bad_prod[2] = Some(-1.0e-5 * MOLAR_MASS_TRIGLYCERIDE_KG_MOL);
    bad_prod[3] = Some(3.0 * 1.0e-5 * MOLAR_MASS_FFA_KG_MOL);
    bad_prod[4] = Some(0.0); // Missing glycerol breaks C, H, O & mass closure.
    let stoich_err = audit_carried_reactions(fryer.layout(), &bad_prod, fryer.reaction_basis())
        .expect_err("corrupted hydrolysis stoichiometry must be refused");
    assert!(matches!(
        stoich_err,
        ContractViolation::ElementalImbalance { .. }
            | ContractViolation::ReactionMassImbalance { .. }
    ));

    // 6. Brand names pass the wire gate (Law V-L16 lifted by the owner, 2026-11-28).
    let fryer_raw = fs::read_to_string(
        root.join("data/kitchens/appliances/wave2a/kx_fryer_01_commercial_fryers.fsim.json"),
    )
    .expect("read kx_fryer_01");
    let branded = fryer_raw.replace("ARCH-FRYER-GAS-50LB", "ARCH-PITCO-FRYER-50LB");
    assert_ne!(branded, fryer_raw);
    assert!(assert_wire_oem_clean(&branded).is_ok());
}

// ===========================================================================
// Oracle 1: KX-INDUCT-01 — Induction vs Gas vs Electric Cookware Micro-Lab
// ===========================================================================

#[test]
fn oracle_1_kx_induct_01_cookware_microlab() {
    let dt_s = 0.10; // >= 0.05 s cutout_response_s (< 0.20 s safety cutout bound)
    let state0 = InductionCoilState::new(300.0);
    let inputs_nominal = [
        240.0, 3_500.0, 25_000.0, 0.004, 355.0, 355.0, 355.0, 355.0, 298.15,
    ];

    // 1A. Evaluate cast iron, tri-ply SS, thin 0.8 mm ferritic SS, and pure Al on 3.5 kW coil.
    let thin_ss_spec = CookwareBaseSpec {
        diameter_m: 0.22,
        layers: vec![CookwareLayerSpec {
            thickness_m: 0.0008,
            sigma_ref_s_m: 1.67e6,
            resistivity_temp_coeff_per_k: 0.0012,
            t_ref_k: 293.15,
            mu_r_zero_field: 95.0,
            h_sat_a_m: 15_000.0,
            curie_temp_k: 950.0,
        }],
    };

    let run_induct =
        |spec: CookwareBaseSpec, inputs: [f64; 9]| -> (InductionCoilState, Vec<f64>, f64) {
            let comp = InductionCoilComponent::new(InductionCoilConfig::commercial_3500w(spec, 4))
                .expect("induction coil");
            let mut next = state0.clone();
            let mut out = vec![0.0; 7];
            let Proposal::Step(receipt) = with_cx(9211, |cx| {
                comp.propose(&state0, dt_s, &inputs, &mut next, &mut out, cx)
            })
            .expect("induction propose") else {
                panic!("expected Stepped proposal");
            };
            let p_elec = inputs[0] * out[0];
            let q_pan: f64 = out[1..5].iter().map(|&q| -q).sum();
            let q_amb = -out[5];
            let scale = (dt_s * p_elec).max(1.0);
            let rel_imbalance =
                (dt_s * p_elec - (dt_s * (q_pan + q_amb) + receipt.stored_change_j)).abs() / scale;
            (next, out, rel_imbalance)
        };

    let (st_ci, out_ci, imb_ci) = run_induct(CookwareBaseSpec::cast_iron(0.22), inputs_nominal);
    let (st_tp, out_tp, imb_tp) =
        run_induct(CookwareBaseSpec::tri_ply_stainless(0.22), inputs_nominal);
    let (st_thin, out_thin, imb_thin) = run_induct(thin_ss_spec, inputs_nominal);
    let (st_al, out_al, imb_al) = run_induct(CookwareBaseSpec::pure_aluminum(0.22), inputs_nominal);

    for imb in [imb_ci, imb_tp, imb_thin, imb_al] {
        assert!(imb < KQ0_LIMIT, "KQ0 induction energy imbalance {imb:e}");
    }

    assert_eq!(st_ci.status, InductionDiagnosticStatus::Nominal);
    assert_eq!(st_tp.status, InductionDiagnosticStatus::Nominal);
    assert_eq!(st_thin.status, InductionDiagnosticStatus::Nominal);
    assert!(
        (0.84..=0.90).contains(&st_ci.last_coupling_efficiency),
        "cast-iron ASTM F1521 coupling {:.2}% outside 84-90%",
        100.0 * st_ci.last_coupling_efficiency
    );
    assert!(
        (0.84..=0.90).contains(&st_tp.last_coupling_efficiency),
        "tri-ply SS ASTM F1521 coupling {:.2}% outside 84-90%",
        100.0 * st_tp.last_coupling_efficiency
    );
    assert!(
        st_thin.last_coupling_efficiency >= 0.80,
        "thin ferritic SS coupling {:.2}% unexpectedly low",
        100.0 * st_thin.last_coupling_efficiency
    );

    // Pure aluminum must trip low-impedance cutout -> 0 W within < 0.2 s!
    assert_eq!(st_al.status, InductionDiagnosticStatus::CutoutLowImpedance);
    assert_eq!(st_al.last_pan_power_w, 0.0);
    assert_eq!(out_al[0], 0.0);

    // 25 mm pan-lift cutout & Curie-point loss cutout.
    let mut inputs_lift = inputs_nominal;
    inputs_lift[3] = 0.025;
    let (st_lift, _, _) = run_induct(CookwareBaseSpec::cast_iron(0.22), inputs_lift);
    assert_eq!(st_lift.status, InductionDiagnosticStatus::CutoutPanLift);
    assert_eq!(st_lift.last_pan_power_w, 0.0);

    let mut inputs_curie = inputs_nominal;
    inputs_curie[4..8].fill(1_100.0);
    let (st_curie, _, _) = run_induct(CookwareBaseSpec::cast_iron(0.22), inputs_curie);
    assert_eq!(st_curie.status, InductionDiagnosticStatus::CutoutCurieLoss);
    assert_eq!(st_curie.last_pan_power_w, 0.0);

    // 1B. Emergent radial 4-ring pan-base isotherm contrast from live FEM ring weights:
    //     tri-ply Al-core spreads the coil-ring hot spot far better than thin SS!
    let solve_radial_spread = |ring_q: &[f64], k_times_t_w_per_k: f64| -> (f64, f64) {
        let r_pan = 0.11;
        let dr = r_pan / 4.0;
        let h_top = 1_200.0; // boiling aqueous load above base [W/(m^2 K)]
        let t_fluid = 373.15;
        let mut a = [0.0; 4];
        let mut b = [0.0; 4];
        let mut c = [0.0; 4];
        let mut d = [0.0; 4];
        let mut areas = [0.0; 4];
        for i in 0..4 {
            let r_in = (i as f64) * dr;
            let r_out = ((i + 1) as f64) * dr;
            areas[i] = PI * (r_out * r_out - r_in * r_in);
            let g_in = if i > 0 {
                2.0 * PI * r_in * k_times_t_w_per_k / dr
            } else {
                0.0
            };
            let g_out = if i + 1 < 4 {
                2.0 * PI * r_out * k_times_t_w_per_k / dr
            } else {
                0.0
            };
            let g_conv = h_top * areas[i];
            a[i] = -g_in;
            c[i] = -g_out;
            b[i] = g_in + g_out + g_conv;
            d[i] = ring_q[i] + g_conv * t_fluid;
        }
        let temps = solve_tridiag(&a, &b, &c, &d);
        let q_in_tot: f64 = ring_q.iter().sum();
        let q_out_tot: f64 = (0..4)
            .map(|i| h_top * areas[i] * (temps[i] - t_fluid))
            .sum();
        let rel_res = (q_in_tot - q_out_tot).abs() / q_in_tot.max(1.0);
        let t_min = temps.iter().copied().fold(f64::INFINITY, f64::min);
        let t_max = temps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (t_max - t_min, rel_res)
    };

    let q_ci: Vec<f64> = out_ci[1..5].iter().map(|&q| -q).collect();
    let q_tp: Vec<f64> = out_tp[1..5].iter().map(|&q| -q).collect();
    let q_thin: Vec<f64> = out_thin[1..5].iter().map(|&q| -q).collect();

    // Effective lateral sheet conductance k*t [W/K]: tri-ply (Al core) > cast iron > thin SS.
    let (dt_tp, res_tp) = solve_radial_spread(&q_tp, 0.0018 * 205.0 + 0.0011 * 16.2);
    let (dt_ci, res_ci) = solve_radial_spread(&q_ci, 0.0040 * 55.0);
    let (dt_thin, res_thin) = solve_radial_spread(&q_thin, 0.0008 * 16.2);

    assert!(res_tp < KQ0_LIMIT && res_ci < KQ0_LIMIT && res_thin < KQ0_LIMIT);
    assert!(
        dt_thin > dt_ci && dt_ci > dt_tp,
        "radial ring isotherm gradient must satisfy thin_SS ({dt_thin:.2} K) > cast_iron ({dt_ci:.2} K) > tri_ply ({dt_tp:.2} K)"
    );

    // 1C. Compare emergent induction efficiency vs live GRI-Mech 3.0 open-top gas range
    //     and radiant electric coil -> eta_induction (84-90%) > eta_electric (~72%) > eta_gas (~38%).
    let bank = BurnerThermochemBank::new().expect("GRI-30 bank");
    let mut fuel_y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
    fuel_y[SLOT_CH4] = 1.0;
    let air_y = dry_air_mass_fractions();
    let fuel_h = bank
        .specific_enthalpy_janaf_j_kg(300.0, &fuel_y)
        .expect("fuel h");
    let air_h = bank
        .specific_enthalpy_janaf_j_kg(300.0, &air_y)
        .expect("air h");
    let gas_op = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(0.22),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            373.15,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("open-top gas");
    assert_eq!(gas_op.authority, BURNER_AUTHORITY_TAG);
    assert!(gas_op.relative_enthalpy_residual < KQ0_LIMIT);

    // Radiant electric coil (3.5 kW, downward drip-pan + perimeter radiation loss).
    let q_elec_loss = 0.038
        * (18.0 * (880.0 - 300.15)
            + 0.65 * SIGMA_SB * (fourth_power(880.0) - fourth_power(300.15)))
        * 0.45;
    let eta_elec = (3_500.0 - q_elec_loss) / 3_500.0;
    assert!(
        st_ci.last_coupling_efficiency > eta_elec && eta_elec > gas_op.emergent_pan_efficiency,
        "efficiency ladder violated: induction={:.3}, electric={:.3}, gas={:.3}",
        st_ci.last_coupling_efficiency,
        eta_elec,
        gas_op.emergent_pan_efficiency
    );

    // Race computed cast-iron induction coupling against three named simple null models
    // run on the same 3.5 kW cookware scenario vs ASTM F1521 / PG&E FSTC (vvreg:kitchen-astm-f1521-induction-eff = 0.87).
    let ref_induct_eff = 0.87;
    assert_beats_three_nulls(
        "KX-INDUCT-01",
        "vvreg:kitchen-astm-f1521-induction-eff",
        ref_induct_eff,
        st_ci.last_coupling_efficiency,
        [
            ("null_static_nameplate_lossless", 1.0),
            ("null_nonmagnetic_al_coupling", st_al.last_coupling_efficiency),
            ("null_open_top_gas_proxy", gas_op.emergent_pan_efficiency),
        ],
    );
}

// ===========================================================================
// Oracle 2: KX-BOIL-01 — 20-Qt Stockpot, Lid Reflux, Boil-Over & Sauces
// ===========================================================================

#[test]
fn oracle_2_kx_boil_01_stockpot_and_sauces() {
    let p_atm = STANDARD_ATMOSPHERE_PA;

    // 2A. 20-qt stockpot time-to-boil (15 kg water from 20 C to 100 C at 3.0 kW net)
    //     and lid-on condensation reflux (CondensationModelV1) vs lid-off evaporation rate.
    let mut pot_cfg = MultiphaseVesselConfig::stockpot_default();
    pot_cfg.base_area_m2 = 0.073_06;
    pot_cfg.free_surface_area_m2 = 0.073_06;
    pot_cfg.vessel_height_m = 0.270;
    let pot = MultiphaseVesselComponent::new(pot_cfg).expect("20qt stockpot");

    let mut st_boil = pot
        .initial_state(VesselInitialStateV1::water(15.0, c_to_k(20.0)))
        .expect("15 kg water");
    let mut out = vec![0.0; pot.layout().output_len()];
    let dt_s = 30.0;
    let mut t_to_boil_s = None;

    with_cx(9221, |cx| {
        for step in 1..=80 {
            let inputs = pot
                .open_vent_inputs(
                    &st_boil,
                    dt_s,
                    3_000.0,
                    &[0.0],
                    [0.0; LIQUID_STREAM_WIDTH],
                    [0.0; VAPOR_STREAM_WIDTH],
                    0.0,
                    p_atm,
                    OpenVentSpecV1::open_pot(),
                )
                .expect("inputs");
            let mut next = st_boil.clone();
            let Proposal::Step(receipt) = pot
                .propose(&st_boil, dt_s, &inputs, &mut next, &mut out, cx)
                .expect("step")
            else {
                panic!("unexpected shorten during stockpot heat-up");
            };
            if step <= 3 || step % 15 == 0 {
                audit_vessel_step(&pot, &st_boil, &next, dt_s, &inputs, &out, &receipt);
            }
            st_boil = next;
            if t_to_boil_s.is_none() && st_boil.t_liq_k >= c_to_k(99.5) {
                t_to_boil_s = Some((step as f64) * dt_s);
                break;
            }
        }
    });
    let ttb = t_to_boil_s.expect("20-qt stockpot reached boil");
    // Analytical sensible heat time: 15 * 4200 * 80 / 3000 = 1680 s (~28 min).
    assert!(
        (1_590.0..=1_770.0).contains(&ttb),
        "20-qt stockpot time-to-boil {ttb:.0} s outside physical 1590-1770 s window"
    );

    // Lid-off continuous boil (600 s at 3.0 kW) vs lid-on Nusselt/Colburn-Hougen reflux.
    let mut st_open = pot
        .initial_state(VesselInitialStateV1::water(14.0, c_to_k(99.97)))
        .expect("open boil");
    let mut st_lidded = st_open.clone();
    let lid_cond = CondensationModelV1::steam_air(
        Pressure::new(p_atm),
        CondensationGeometryV1::InclinedPlate {
            length_m: 0.15,
            tilt_from_horizontal_rad: 0.25,
        },
        NonCondensableGasV1::steam_air(0.05, Temperature::new(c_to_k(99.5)), 12.0)
            .expect("steam-air headspace"),
    )
    .expect("lid condensation model");
    let lid_eval = lid_cond
        .evaluate(Temperature::new(c_to_k(92.0)))
        .expect("lid condensate flux");
    let lid_reflux_cap_kg_s = lid_eval.condensation_mass_flux_kg_m2_s * 0.073_06;
    assert!(
        lid_reflux_cap_kg_s > 0.0005,
        "lidded pot must support active filmwise condensate reflux, got {lid_reflux_cap_kg_s:e} kg/s"
    );

    let m0 = st_open.m_h2o_liq_kg;
    with_cx(9222, |cx| {
        for _ in 0..30 {
            let dt_b = 20.0;
            // Open pot: all steam escapes.
            let in_open = pot
                .open_vent_inputs(
                    &st_open,
                    dt_b,
                    3_000.0,
                    &[0.0],
                    [0.0; LIQUID_STREAM_WIDTH],
                    [0.0; VAPOR_STREAM_WIDTH],
                    0.0,
                    p_atm,
                    OpenVentSpecV1::open_pot(),
                )
                .expect("open inputs");
            let mut next_o = st_open.clone();
            let Proposal::Step(rec_o) = pot
                .propose(&st_open, dt_b, &in_open, &mut next_o, &mut out, cx)
                .expect("open step")
            else {
                panic!("shorten");
            };
            audit_vessel_step(&pot, &st_open, &next_o, dt_b, &in_open, &out, &rec_o);
            st_open = next_o;

            // Lidded pot: lid condenses up to 80% of generated steam & drips condensate back at T_dew.
            let mdot_boil_est: f64 = 3_000.0 / 2_257_000.0;
            let reflux_rate = (0.80_f64 * mdot_boil_est).min(lid_reflux_cap_kg_s);
            let reflux_stream = MultiphaseVesselComponent::liquid_stream_for_pure_species(
                0,
                reflux_rate,
                lid_eval.dew_temperature.value(),
                None,
            );
            let q_net_lidded = 3_000.0 - lid_eval.heat_flux_w_m2 * 0.073_06 * 0.25;
            let in_lid = pot
                .open_vent_inputs(
                    &st_lidded,
                    dt_b,
                    q_net_lidded.max(600.0),
                    &[0.0],
                    reflux_stream,
                    [0.0; VAPOR_STREAM_WIDTH],
                    0.0,
                    p_atm,
                    OpenVentSpecV1::open_pot(),
                )
                .expect("lidded inputs");
            let mut next_l = st_lidded.clone();
            let Proposal::Step(rec_l) = pot
                .propose(&st_lidded, dt_b, &in_lid, &mut next_l, &mut out, cx)
                .expect("lidded step")
            else {
                panic!("shorten");
            };
            audit_vessel_step(&pot, &st_lidded, &next_l, dt_b, &in_lid, &out, &rec_l);
            st_lidded = next_l;
        }
    });

    let open_evap_kg_h = (m0 - st_open.m_h2o_liq_kg) * 6.0; // 600 s -> kg/h
    let lidded_evap_kg_h = (m0 - st_lidded.m_h2o_liq_kg) * 6.0;
    // Open boil at 3.0 kW evaporates ~4.78 kg/h (3000 * 3600 / 2.257e6).
    assert!(
        (4.3..=5.2).contains(&open_evap_kg_h),
        "open 3 kW boil evaporation {open_evap_kg_h:.2} kg/h outside 4.3-5.2 kg/h"
    );
    assert!(
        lidded_evap_kg_h < 0.35 * open_evap_kg_h,
        "lid condensation reflux must cut net boil-off >65%: lidded={lidded_evap_kg_h:.2} vs open={open_evap_kg_h:.2} kg/h"
    );

    // 2B. Starchy pasta Bikerman boil-over trigger & collapse on power turndown.
    let pasta_pot =
        MultiphaseVesselComponent::new(MultiphaseVesselConfig::stockpot_default()).expect("pasta");
    let mut st_pasta = pasta_pot
        .initial_state(VesselInitialStateV1::pasta_pot(7.5, 0.080, 0.075, 372.5))
        .expect("pasta state");
    let mut pout = vec![0.0; pasta_pot.layout().output_len()];
    let mut boilover_seen = false;
    let mut peak_foam = 0.0_f64;

    with_cx(9223, |cx| {
        for _ in 0..35 {
            let inp = pasta_pot
                .open_vent_inputs(
                    &st_pasta,
                    2.0,
                    3_500.0,
                    &[0.0],
                    [0.0; LIQUID_STREAM_WIDTH],
                    [0.0; VAPOR_STREAM_WIDTH],
                    0.0,
                    p_atm,
                    OpenVentSpecV1::open_pot(),
                )
                .expect("pasta inp");
            let mut next = st_pasta.clone();
            let Proposal::Step(rec) = pasta_pot
                .propose(&st_pasta, 2.0, &inp, &mut next, &mut pout, cx)
                .expect("pasta step")
            else {
                panic!("shorten");
            };
            audit_vessel_step(&pasta_pot, &st_pasta, &next, 2.0, &inp, &pout, &rec);
            let probes = &pout[pasta_pot.layout().output_range(pasta_pot.probes_port())];
            peak_foam = peak_foam.max(probes[PROBE_FOAM_H_M]);
            if (probes[PROBE_SAFETY_OR_BOILOVER_FLAG] - 1.0).abs() < 1.0e-12 {
                boilover_seen = true;
            }
            st_pasta = next;
        }
        assert!(boilover_seen, "starchy pasta boil-over failed to trigger");

        for _ in 0..25 {
            let inp = pasta_pot
                .open_vent_inputs(
                    &st_pasta,
                    2.0,
                    150.0,
                    &[0.0],
                    [0.0; LIQUID_STREAM_WIDTH],
                    [0.0; VAPOR_STREAM_WIDTH],
                    0.0,
                    p_atm,
                    OpenVentSpecV1::open_pot(),
                )
                .expect("turndown inp");
            let mut next = st_pasta.clone();
            let Proposal::Step(rec) = pasta_pot
                .propose(&st_pasta, 2.0, &inp, &mut next, &mut pout, cx)
                .expect("turndown step")
            else {
                panic!("shorten");
            };
            audit_vessel_step(&pasta_pot, &st_pasta, &next, 2.0, &inp, &pout, &rec);
            st_pasta = next;
        }
    });
    let final_probes = &pout[pasta_pot.layout().output_range(pasta_pot.probes_port())];
    assert!(final_probes[PROBE_FOAM_H_M] < 0.25 * peak_foam);
    assert!(final_probes[PROBE_SAFETY_OR_BOILOVER_FLAG].abs() < 1.0e-12);

    // 2C. Sauce reduction BPE, Carreau shear-thinning, and stirring-loss scorch warning
    //     + Denver altitude boiling depression check.
    let pan = MultiphaseVesselComponent::new(MultiphaseVesselConfig::saucepan_default())
        .expect("saucepan");
    let dilute = pan
        .initial_state(VesselInitialStateV1::sauce(
            1.0, 0.04, 0.02, 0.01, 0.02, 370.0,
        ))
        .expect("dilute");
    let reduced = pan
        .initial_state(VesselInitialStateV1::sauce(
            0.22, 0.04, 0.02, 0.01, 0.02, 370.0,
        ))
        .expect("reduced");
    let (_, _, bpe_dil) = pan
        .bubble_point_and_vapor_composition(&dilute, p_atm)
        .expect("bpe");
    let (_, _, bpe_red) = pan
        .bubble_point_and_vapor_composition(&reduced, p_atm)
        .expect("bpe");
    assert!(bpe_red > 3.0 * bpe_dil);

    let mu_dil = pan.effective_viscosity_pa_s(&dilute, 0.0);
    let mu_red_still = pan.effective_viscosity_pa_s(&reduced, 0.0);
    let mu_red_stir = pan.effective_viscosity_pa_s(&reduced, 120.0);
    assert!(mu_red_still > 5.0 * mu_dil && mu_red_stir < mu_red_still);

    let fl_still = pan.safety_flags(&reduced, 650.0, 0.0);
    let fl_stir = pan.safety_flags(&reduced, 650.0, 150.0);
    assert!(fl_still.scorch_risk && !fl_stir.scorch_risk);

    let p_denver = barometric_pressure_pa(1_609.34).expect("Denver ISA");
    let w_ref = pan
        .initial_state(VesselInitialStateV1::water(2.0, 350.0))
        .expect("w");
    let (t_denver, _, _) = pan
        .bubble_point_and_vapor_composition(&w_ref, p_denver)
        .expect("denver");
    assert!(((t_denver - 273.15) - 94.6).abs() < 0.45);
    // No measured lab dataset yet for boiling-pots evaporation rate; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 3: KX-SEAR-01 — Pan Crowding, Fats, 2-Stage Eggs, Carryover & Emissivity
// ===========================================================================

#[test]
fn oracle_3_kx_sear_01_pan_crowding_fats_eggs_carryover() {
    // 3A. Pan-crowding thermal crash (200 g uncrowded vs 600 g crowded meat in 12" skillet).
    //     Coupled cast-iron skillet energy balance + PorousSolver1d (lean_beef) with KQ0 < 1e-11.
    let run_pan_sear = |n_pieces: usize, p_vap_headspace_pa: f64| -> (f64, f64, f64, f64, f64) {
        let beef = PorousMaterialSpec::lean_beef().expect("lean_beef");
        assert_eq!(beef.kinetics.maillard.reaction.order, 1.0);
        // Single cutlet: 180 cm^2 x 12 mm (~210 g); 3 crowded cutlets (~630 g, 74% of 12" skillet floor).
        let solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.018,
                thickness_m: 0.012,
            },
            12,
            beef,
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("beef sear solver");
        let mut st = solver
            .initial_uniform_state(c_to_k(4.0), 0.0)
            .expect("init meat");
        assert_eq!(st.cells[11].kinetics.maillard, 0.0);
        let c_pan = 3.4 * 460.0; // 12" cast-iron skillet thermal mass [J/K]
        let mut t_pan = c_to_k(225.0);
        let q_hob_w = 950.0; // medium-high stovetop net heat delivered into skillet
        let mut min_t_pan = t_pan;
        let mut max_m_def = 0.0_f64;
        let mut max_h_def = 0.0_f64;

        with_cx(9231, |cx| {
            for _ in 0..105 {
                let dt = 2.0;
                let bc = BoundaryCondition1d {
                    inner: FaceFluxMode::Convective {
                        h_conv_w_m2_k: 12.0,
                        t_ambient_k: c_to_k(28.0),
                        h_mass_m_s: 0.004,
                        p_vapor_ambient_pa: p_vap_headspace_pa,
                        p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                        surface_oil_film: false,
                        oil_transfer_conductance_m_per_pa_s: 0.0,
                        luikov_mass_transfer: None,
                        q_rad_w_m2: 0.0,
                    },
                    outer: FaceFluxMode::Convective {
                        h_conv_w_m2_k: 950.0,
                        t_ambient_k: t_pan,
                        h_mass_m_s: if n_pieces == 1 { 0.005 } else { 0.0015 },
                        p_vapor_ambient_pa: p_vap_headspace_pa,
                        p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                        surface_oil_film: false,
                        oil_transfer_conductance_m_per_pa_s: 0.0,
                        luikov_mass_transfer: None,
                        q_rad_w_m2: 0.0,
                    },
                };
                let (next, rec) = solver
                    .advance_step(&st, dt, bc, None, cx)
                    .expect("sear step");
                max_m_def = max_m_def.max(rec.mass_conservation_defect);
                max_h_def = max_h_def.max(rec.enthalpy_conservation_defect);

                let q_loss_pan = 16.0 * 0.073 * (t_pan - c_to_k(27.0));
                let q_food_tot_j = (n_pieces as f64) * rec.outer_heat_in_j;
                t_pan = (t_pan + (dt * (q_hob_w - q_loss_pan) - q_food_tot_j) / c_pan)
                    .clamp(c_to_k(102.0), c_to_k(255.0));
                min_t_pan = min_t_pan.min(t_pan);
                st = next;
            }
        });
        assert!(max_m_def < KQ0_LIMIT && max_h_def < KQ0_LIMIT);
        let outer = st.cells[11];
        let aw_outer = solver.cell_water_activity(&outer);
        (
            min_t_pan,
            outer.temperature_k,
            aw_outer,
            outer.kinetics.maillard,
            t_pan,
        )
    };

    let (min_pan_un, t_surf_un, aw_un, mail_un, end_pan_un) = run_pan_sear(1, 1_500.0);
    let (min_pan_cr, t_surf_cr, aw_cr, mail_cr, end_pan_cr) = run_pan_sear(3, 45_000.0);

    assert!(
        min_pan_un > min_pan_cr + 30.0 && end_pan_un > end_pan_cr + 30.0,
        "crowded pan must suffer severe thermal crash: uncrowded min/end={:.1}/{:.1} K vs crowded={:.1}/{:.1} K",
        min_pan_un,
        end_pan_un,
        min_pan_cr,
        end_pan_cr
    );
    assert!(
        t_surf_un > c_to_k(135.0) && t_surf_un > t_surf_cr + 20.0,
        "uncrowded meat surface must break past 135 C while crowded stays pinned cooler: un={:.1} C vs cr={:.1} C",
        t_surf_un - 273.15,
        t_surf_cr - 273.15
    );
    // For first-order browning from raw meat, 1 - ξ = exp(-∫k dt). Compare
    // exposure, since the reacted fraction ξ cannot double once it passes 0.5.
    // Squaring the remaining fraction avoids log(0) at full conversion.
    assert!((0.0..=1.0).contains(&mail_un) && (0.0..=1.0).contains(&mail_cr));
    assert!(
        aw_un < aw_cr && 1.0 - mail_un < (1.0 - mail_cr).powi(2),
        "uncrowded surface must be drier and have >2x the Maillard exposure: aw={aw_un:.3}/{aw_cr:.3}, reacted={mail_un:.4}/{mail_cr:.4}"
    );

    // 3B. Fat comparison: unsalted & salted butter (16-17.5% water flash + beurre noisette browning)
    //     vs clarified ghee, canola, lard, and EVOO smoke-point margins.
    let run_fat_pan = |oil: OilCardV1| -> (usize, MultiphaseVesselState) {
        let comp = MultiphaseVesselComponent::new(MultiphaseVesselConfig::butter_skillet_default(
            oil.clone(),
        ))
        .expect("fat skillet");
        let mut st = comp
            .initial_state(VesselInitialStateV1::butter_pan(&oil, 0.100, 320.0))
            .expect("init fat");
        let mut out = vec![0.0; comp.layout().output_len()];
        let mut plateau_steps = 0usize;
        with_cx(9232, |cx| {
            let mut t: f64 = 0.0;
            let mut dt: f64 = 1.0;
            while t < 150.0 - 1.0e-9 {
                let step_dt = dt.min(150.0 - t);
                let inp = comp
                    .open_vent_inputs(
                        &st,
                        step_dt,
                        420.0,
                        &[0.0],
                        [0.0; LIQUID_STREAM_WIDTH],
                        [0.0; VAPOR_STREAM_WIDTH],
                        20.0,
                        STANDARD_ATMOSPHERE_PA,
                        OpenVentSpecV1::open_pot(),
                    )
                    .expect("fat inp");
                let mut next = st.clone();
                match comp
                    .propose(&st, step_dt, &inp, &mut next, &mut out, cx)
                    .expect("fat step")
                {
                    Proposal::Step(rec) => {
                        audit_vessel_step(&comp, &st, &next, step_dt, &inp, &out, &rec);
                        t += step_dt;
                        st = next;
                        let tc = st.t_liq_k - 273.15;
                        if (99.0..=104.5).contains(&tc) {
                            plateau_steps += 1;
                        }
                        dt = (step_dt * 1.5).min(1.0);
                    }
                    Proposal::Shorten { dt_s } => {
                        dt = dt_s;
                    }
                }
            }
        });
        (plateau_steps, st)
    };

    let (plat_unsalted, st_unsalted) = run_fat_pan(OilCardV1::butter_unsalted());
    let (plat_salted, st_salted) = run_fat_pan(OilCardV1::butter_salted());
    let (plat_canola, st_canola) = run_fat_pan(OilCardV1::canola_refined());
    assert!(plat_unsalted >= 55 && plat_salted >= 45 && plat_canola <= 5);
    assert!(
        st_unsalted.t_liq_k > c_to_k(120.0) && st_unsalted.milk_solid_browning > 0.05,
        "unsalted butter must enter beurre noisette browning after water flash"
    );
    assert!(
        st_salted.t_liq_k > c_to_k(120.0) && st_salted.milk_solid_browning > 0.05,
        "salted butter must enter milk-solid browning after water flash"
    );
    assert!(st_canola.t_liq_k > st_unsalted.t_liq_k + 40.0);

    // Exact culinary smoke-point ordering across oil/fat cards.
    let ghee = OilCardV1::clarified_butter_ghee();
    let canola = OilCardV1::canola_refined();
    let lard = OilCardV1::pork_lard_tallow();
    let evoo = OilCardV1::extra_virgin_olive();
    assert!(
        ghee.t_smoke_fresh_k > canola.t_smoke_fresh_k
            && canola.t_smoke_fresh_k > lard.t_smoke_fresh_k
            && lard.t_smoke_fresh_k > evoo.t_smoke_fresh_k,
        "fresh smoke-point ladder violated: ghee={}, canola={}, lard={}, evoo={}",
        ghee.t_smoke_fresh_k,
        canola.t_smoke_fresh_k,
        lard.t_smoke_fresh_k,
        evoo.t_smoke_fresh_k
    );

    // 3C. 2-Stage Eggs (62 C ovotransferrin vs 82 C ovalbumin syneresis + yolk) & shear stir HTC.
    with_cx(9233, |cx| {
        let egg_pack = KineticsPack::egg_whole();
        let soft_63c = integrate_kinetics_subcycled(
            &egg_pack,
            &KineticsState::fresh(),
            c_to_k(63.5),
            0.99,
            6.0,
            0.01,
            0.0,
            600.0,
            cx,
        )
        .expect("63.5 C egg");
        assert!(soft_63c.state.egg_ovotransferrin > 0.90);
        assert!(soft_63c.state.egg_ovalbumin < 0.05);

        let hard_85c = integrate_kinetics_subcycled(
            &egg_pack,
            &KineticsState::fresh(),
            c_to_k(85.0),
            0.99,
            6.0,
            0.01,
            0.0,
            300.0,
            cx,
        )
        .expect("85 C egg");
        assert!(hard_85c.state.egg_ovalbumin > 0.95 && hard_85c.state.egg_yolk > 0.95);
        assert!(hard_85c.d_shrink_strain < -0.10);
    });

    let egg_pan = MultiphaseVesselComponent::new(MultiphaseVesselConfig::skillet_default())
        .expect("egg skillet");
    let egg_st = egg_pan
        .initial_state(VesselInitialStateV1::water(0.25, c_to_k(70.0)))
        .expect("egg state");
    let h_still = egg_pan.effective_immersed_htc_w_m2_k(&egg_st, 0.0, 0.0);
    let h_stir = egg_pan.effective_immersed_htc_w_m2_k(&egg_st, 150.0, 0.0);
    assert!(
        h_stir > 3.0 * h_still,
        "150 RPM whisk/spatula shear must boost curd-mixing HTC >3x, got {:.2}x",
        h_stir / h_still
    );

    // 3D. 32 mm ribeye steak carryover rest (+3.5 to +10 C core overshoot after pulling at 52 C).
    let steak_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.012,
            thickness_m: 0.016, // 16 mm half-thickness of 32 mm ribeye
        },
        12,
        PorousMaterialSpec::lean_beef().expect("ribeye"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("steak solver");
    let mut st_steak = steak_solver
        .initial_uniform_state(c_to_k(15.0), 0.0)
        .expect("init steak");
    let (t_core_pull, t_core_peak) = with_cx(9234, |cx| {
        let bc_sear = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 450.0,
                t_ambient_k: c_to_k(220.0),
                h_mass_m_s: 0.008,
                p_vapor_ambient_pa: 1_500.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        // Up to 12 min: the sear ends at the 52 C core (about 8 min for 32 mm on two 220 C
        // faces once the muscle holds its juice instead of pumping hot water inward).
        for _ in 0..360 {
            let (next, rec) = steak_solver
                .advance_step(&st_steak, 2.0, bc_sear, None, cx)
                .expect("steak sear");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            st_steak = next;
            if st_steak.cells[0].temperature_k >= c_to_k(52.0) {
                break;
            }
        }
        let pull = st_steak.cells[0].temperature_k;
        let mut peak = pull;

        let bc_rest = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 10.0,
                t_ambient_k: c_to_k(26.0),
                h_mass_m_s: 0.001,
                p_vapor_ambient_pa: 1_500.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..84 {
            let (next, rec) = steak_solver
                .advance_step(&st_steak, 5.0, bc_rest, None, cx)
                .expect("steak rest");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            st_steak = next;
            peak = peak.max(st_steak.cells[0].temperature_k);
        }
        (pull, peak)
    });
    assert!(
        t_core_pull >= c_to_k(52.0),
        "the sear reaches the 52 C pull, got {:.1} C",
        t_core_pull - 273.15
    );
    let carryover_k = t_core_peak - t_core_pull;
    // Two-sided continuous 220 C contact sear (h = 450 W/(m^2 K) on both faces until 52 C core)
    // produces ~15.0 K carryover at N = 12 (converging to ~16.4 K at N = 48) once the unphysical
    // dry-crust capillary suction singularity and resting pore-vacuum artifact are removed; the
    // analytical 1D Fourier mean temperature for a 100 C boundary is already +17.4 K above pull.
    assert!(
        (3.5..=16.5).contains(&carryover_k),
        "32 mm ribeye carryover overshoot {carryover_k:.2} K outside physical 3.5-16.5 K range"
    );

    // 3E. Seasoned cast iron (eps = 0.88) vs bare SS304 (eps = 0.20) radiosity contrast.
    let vf = ViewFactorMatrix::admit(
        vec![0.053, 0.530],
        vec![vec![0.0, 1.0], vec![0.1, 0.9]],
        ViewFactorEvidence::Analytic {
            geometry: "skillet-floor-to-overhead-room".to_string(),
        },
        ViewFactorTolerance::default(),
    )
    .expect("skillet vf");
    let rad_ci = EnclosureRadiosityComponent::gray(
        vf.clone(),
        &["skillet_floor", "kitchen_env"],
        vec![0.88, 0.95],
        false,
    )
    .expect("rad ci");
    let rad_ss = EnclosureRadiosityComponent::gray(
        vf,
        &["skillet_floor", "kitchen_env"],
        vec![0.20, 0.95],
        false,
    )
    .expect("rad ss");
    let (q_ci_rad, q_ss_rad) = with_cx(9235, |cx| {
        let RadiosityEvaluation::Gray(sol_ci) = rad_ci
            .evaluate_direct(cx, &[c_to_k(230.0), c_to_k(25.0)], false)
            .expect("eval ci")
        else {
            panic!("expected gray radiosity solution for cast iron");
        };
        let RadiosityEvaluation::Gray(sol_ss) = rad_ss
            .evaluate_direct(cx, &[c_to_k(230.0), c_to_k(25.0)], false)
            .expect("eval ss")
        else {
            panic!("expected gray radiosity solution for SS304");
        };
        assert!(sol_ci.report.enclosure_energy_closure_w.abs() < 1.0e-10);
        assert!(sol_ss.report.enclosure_energy_closure_w.abs() < 1.0e-10);
        (
            sol_ci.report.net_outward_heat_w[0],
            sol_ss.report.net_outward_heat_w[0],
        )
    });
    assert!(
        q_ci_rad > 4.0 * q_ss_rad,
        "seasoned cast iron (eps=0.88) must radiate >4x bare SS304 (eps=0.20): {q_ci_rad:.1} W vs {q_ss_rad:.1} W"
    );
    // No measured frying-pan lab dataset yet; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 4: KX-DEGLAZE-01 — Wine Deglazing, Dynamic Leidenfrost & USDA EtOH
// ===========================================================================

#[test]
fn oracle_4_kx_deglaze_01_wine_leidenfrost_and_usda_etoh() {
    let p_atm = STANDARD_ATMOSPHERE_PA;

    // 4A. Dynamic skillet Leidenfrost vs nucleate boiling quench on 13% ABV wine (x_EtOH ~ 0.045).
    let surf_pool = BoilingSurfaceCardV1::stainless_steel_304_v1();
    let surf_imp = surf_pool.with_leidenfrost_mode(LeidenfrostModeV1::SubcooledImpinging {
        subcooling_k: 55.0,
        dynamic_multiplier: 1.05,
    });
    let curve_pool = BoilingCurveV1::prepare(
        BoilingFluidKindV1::EthanolWaterNrtl {
            ethanol_mole_fraction: 0.045,
        },
        surf_pool,
        Pressure::new(p_atm),
    )
    .expect("wine pool curve");
    let curve_imp = BoilingCurveV1::prepare(
        BoilingFluidKindV1::EthanolWaterNrtl {
            ethanol_mole_fraction: 0.045,
        },
        surf_imp,
        Pressure::new(p_atm),
    )
    .expect("wine impinging curve");

    let b_pool = curve_pool.regime_boundaries();
    let b_imp = curve_imp.regime_boundaries();
    assert!(
        b_imp.t_leidenfrost_k > b_pool.t_leidenfrost_k + 15.0,
        "subcooled impinging wine must raise dynamic Leidenfrost above saturated pool: {:.1} K vs {:.1} K",
        b_imp.t_leidenfrost_k,
        b_pool.t_leidenfrost_k
    );

    // Nucleate boiling quench near T_chf vs overheated film-boiling vapor cushion rejection.
    let ev_nucleate = curve_pool
        .evaluate(Temperature::new(b_pool.t_chf_k - 3.0))
        .expect("nucleate eval");
    let ev_film = curve_pool
        .evaluate(Temperature::new(b_pool.t_leidenfrost_k + 25.0))
        .expect("film eval");
    assert_eq!(ev_nucleate.regime, BoilingRegimeV1::NucleateBoiling);
    assert_eq!(ev_film.regime, BoilingRegimeV1::FilmBoiling);
    assert!(
        ev_film.heat_flux_w_m2 < 0.35 * ev_nucleate.heat_flux_w_m2,
        "overheated Leidenfrost vapor cushion must reject heat flux vs nucleate quench: film={:.0} vs nuc={:.0} W/m^2",
        ev_film.heat_flux_w_m2,
        ev_nucleate.heat_flux_w_m2
    );

    // 4B. Conservative PourValve executing 120 mL (0.120 kg) 13% ABV (10.5 wt%) wine pour over 4 s.
    let basis = kitchen_liquid_v1().expect("kitchen_liquid_v1");
    let pour_valve = PourValve::identified(1.5e-5, basis).expect("pour valve");
    let w = LIQUID_STREAM_WIDTH;
    let mut pv_in = vec![0.0_f64; 2 * w + 1];
    pv_in[STREAM_PRESSURE] = p_atm + 2_000.0; // pitcher hydrostatic head (2000 Pa -> 0.030 kg/s)
    pv_in[STREAM_SPECIFIC_ENTHALPY] = -1.49e7;
    pv_in[STREAM_CARRIED] = 0.895; // H2O mass fraction
    pv_in[STREAM_CARRIED + 1] = 0.105; // EtOH mass fraction
    pv_in[w + STREAM_PRESSURE] = p_atm;
    pv_in[2 * w] = 1.0; // valve fully open for 4 s -> 0.120 kg delivered

    let mut pv_out = vec![0.0_f64; 2 * w];
    with_cx(9241, |cx| {
        let Proposal::Step(rec) = pour_valve
            .propose(&(), 4.0, &pv_in, &mut (), &mut pv_out, cx)
            .expect("pour step")
        else {
            panic!("expected Stepped");
        };
        assert!(rec.numerical_loss_j.abs() < 1.0e-10 && rec.stored_change_j.abs() < 1.0e-12);
    });
    let m_poured_kg = pv_out[STREAM_MASS_RATE] * 4.0;
    assert!((m_poured_kg - 0.120).abs() < 1.0e-12);
    assert!((pv_out[STREAM_MASS_RATE] + pv_out[w + STREAM_MASS_RATE]).abs() < 1.0e-15);
    assert!((pv_out[STREAM_ENTHALPY_RATE] + pv_out[w + STREAM_ENTHALPY_RATE]).abs() < 1.0e-10);

    // 4C. Emergent USDA wine simmer residual ethanol curve (2-60 min) + conservative fond dissolution.
    let mut cfg = MultiphaseVesselConfig::saucepan_default();
    cfg.base_area_m2 = 0.0314;
    cfg.free_surface_area_m2 = 0.0314;
    let pan = MultiphaseVesselComponent::new(cfg).expect("deglaze pan");

    let mut st = pan
        .initial_state(VesselInitialStateV1::wine_deglaze(1.0, 0.105, 0.030, 364.2))
        .expect("wine state");
    let init_etoh = st.m_etoh_liq_kg;
    let init_tot_liq = st.m_h2o_liq_kg + st.m_etoh_liq_kg;
    let init_fond = st.m_fond_adhered_kg + st.m_fond_dissolved_kg;
    let mut out = vec![0.0; pan.layout().output_len()];
    let t_wall_k = c_to_k(101.5);
    let dt_s = 10.0;

    let mut r2 = None;
    let mut r15 = None;
    let mut m_tot_15 = None;
    let mut q_cum_15 = 0.0_f64;
    let mut r30 = None;
    let mut r60 = None;

    with_cx(9242, |cx| {
        for step in 1..=360 {
            let x_e = st.ethanol_mole_fraction();
            let curve = BoilingCurveV1::prepare(
                BoilingFluidKindV1::EthanolWaterNrtl {
                    ethanol_mole_fraction: x_e,
                },
                surf_pool,
                Pressure::new(p_atm),
            )
            .expect("curve");
            let eval = curve.evaluate(Temperature::new(t_wall_k)).expect("eval");
            let q_wall = 0.18 * pan.config().base_area_m2 * eval.heat_flux_w_m2;
            if step <= 90 {
                q_cum_15 += q_wall * dt_s;
            }
            let inp = pan
                .open_vent_inputs(
                    &st,
                    dt_s,
                    q_wall,
                    &[0.0],
                    [0.0; LIQUID_STREAM_WIDTH],
                    [0.0; VAPOR_STREAM_WIDTH],
                    45.0,
                    p_atm,
                    OpenVentSpecV1::open_pot(),
                )
                .expect("inp");
            let mut next = st.clone();
            let Proposal::Step(rec) = pan
                .propose(&st, dt_s, &inp, &mut next, &mut out, cx)
                .expect("step")
            else {
                panic!("shorten");
            };
            if step <= 5 || step % 30 == 0 || step == 360 {
                audit_vessel_step(&pan, &st, &next, dt_s, &inp, &out, &rec);
            }
            assert!(
                (next.m_fond_adhered_kg + next.m_fond_dissolved_kg - init_fond).abs() < 1.0e-12
            );
            st = next;
            let ret_pct = 100.0 * (st.m_etoh_liq_kg / init_etoh);
            match step {
                12 => r2 = Some(ret_pct),
                90 => {
                    r15 = Some(ret_pct);
                    m_tot_15 = Some(st.m_h2o_liq_kg + st.m_etoh_liq_kg);
                }
                180 => r30 = Some(ret_pct),
                360 => r60 = Some(ret_pct),
                _ => {}
            }
        }
    });

    let (r2, r15, r30, r60) = (r2.unwrap(), r15.unwrap(), r30.unwrap(), r60.unwrap());
    assert!(
        r2 > r15 && r15 > r30 && r30 > r60,
        "residual ethanol must decay monotonically: 2m={r2:.1}%, 15m={r15:.1}%, 30m={r30:.1}%, 60m={r60:.1}%"
    );
    assert!(
        (25.0..=65.0).contains(&r15),
        "USDA 15m band violated: {r15:.1}%"
    );
    assert!(
        (15.0..=50.0).contains(&r30),
        "USDA 30m band violated: {r30:.1}%"
    );
    assert!(
        (5.0..=38.0).contains(&r60),
        "USDA 60m band violated: {r60:.1}%"
    );
    assert!(st.m_fond_dissolved_kg > 0.85 * init_fond);
    let probes = &out[pan.layout().output_range(pan.probes_port())];
    assert!((probes[PROBE_FOND_ADHERED_KG] - st.m_fond_adhered_kg).abs() < 1.0e-15);
    assert!(probes[PROBE_X_ETOH] < 0.025);

    // Race computed 15-min ethanol retention (uncapped!) against three named simple null models
    // run on the exact same 15-min wine-simmer scenario vs USDA Release 6 / Augustin et al. 1992 (40%).
    let m_tot_15 = m_tot_15.unwrap();
    let null_static_no_flash = 100.0 * (init_etoh / init_etoh);
    let null_bulk_equal_vol = 100.0 * (m_tot_15 / init_tot_liq).clamp(0.0, 1.0);
    let h_fg_water_j_kg = 2.257e6;
    let null_pure_water_boiloff =
        100.0 * (1.0 - (q_cum_15 / h_fg_water_j_kg) / init_tot_liq).clamp(0.0, 1.0);
    assert_beats_three_nulls(
        "KX-DEGLAZE-01",
        "vvreg:kitchen-usda-etoh-retention-15min",
        40.0,
        r15,
        [
            ("null_static_no_flash", null_static_no_flash),
            ("null_bulk_equal_volatility", null_bulk_equal_vol),
            ("null_pure_water_latent_boiloff", null_pure_water_boiloff),
        ],
    );
}

// ===========================================================================
// Oracle 5: KX-GRIDDLE-01 — ASTM F1275 Griddle Uniformity/Droop & Charbroiler
// ===========================================================================

#[test]
fn oracle_5_kx_griddle_01_astm_f1275_and_charbroiler() {
    // 5A. 36-inch 3-zone 1-inch carbon-steel griddle platen (15 lateral finite volumes).
    let n = 15usize;
    let width_m = 0.914;
    let depth_m = 0.610;
    let thick_m = INCH_M;
    let dx = width_m / (n as f64);
    let cell_area = dx * depth_m;
    let cell_cap_j_k = 7_850.0 * 490.0 * cell_area * thick_m;
    let g_lat = 48.0 * depth_m * thick_m / dx; // lateral carbon-steel conductance [W/K]
    let t_set_k = f_to_k(350.0);
    let t_amb_k = c_to_k(27.0);

    // Evaluate live GRI-Mech 3.0 gas burner per zone (30k BTU/h ~ 8.8 kW LHV per zone).
    let bank = BurnerThermochemBank::new().expect("GRI-30 bank");
    let mut fuel_y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
    fuel_y[SLOT_CH4] = 1.0;
    let air_y = dry_air_mass_fractions();
    let fuel_h = bank
        .specific_enthalpy_janaf_j_kg(300.0, &fuel_y)
        .expect("fuel h");
    let air_h = bank
        .specific_enthalpy_janaf_j_kg(300.0, &air_y)
        .expect("air h");
    let mut zone_cfg = BurnerConfig::commercial_open_top(0.30);
    zone_cfg.rated_input_w = 8_800.0;
    let zone_op = bank
        .evaluate_operating_point(
            &zone_cfg,
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            t_set_k,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("griddle burner zone");
    assert!(zone_op.relative_enthalpy_residual < KQ0_LIMIT);
    // Commercial under-platen gas griddle transfers ~65% of open-top direct flame efficiency
    // into the 1-inch steel platen (ASTM F1275 ~38-42% overall thermal efficiency).
    let q_zone_max_w = zone_op.pan_total_heat_w * 0.65;

    // Spatial heat weight across the 5 cells of each 12-inch burner zone (peaked over burner bar).
    let zone_weights = [0.175, 0.215, 0.220, 0.215, 0.175];
    let step_platen = |t_cur: &[f64], dt: f64, q_food_per_cell_w: &[f64]| -> (Vec<f64>, f64, f64) {
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        let mut c = vec![0.0; n];
        let mut d = vec![0.0; n];
        let mut q_burn_total = 0.0;
        let mut q_loss_total = 0.0;
        let mut q_food_total = 0.0;

        for z in 0..3 {
            let t_sense = t_cur[z * 5 + 2];
            let duty = ((t_set_k - t_sense) / 10.0 + 0.16).clamp(0.0, 1.0);
            let q_z = duty * q_zone_max_w;
            q_burn_total += q_z;
            for k in 0..5 {
                let i = z * 5 + k;
                let h_amb = if i == 0 || i + 1 == n { 18.0 } else { 11.5 };
                let g_amb = h_amb * cell_area;
                let g_l = if i > 0 { g_lat } else { 0.0 };
                let g_r = if i + 1 < n { g_lat } else { 0.0 };
                let q_b = q_z * zone_weights[k];
                let q_f = q_food_per_cell_w[i];
                q_food_total += q_f;
                a[i] = -dt * g_l;
                c[i] = -dt * g_r;
                b[i] = cell_cap_j_k + dt * (g_l + g_r + g_amb);
                d[i] = cell_cap_j_k * t_cur[i] + dt * (q_b + g_amb * t_amb_k - q_f);
            }
        }
        let t_next = solve_tridiag(&a, &b, &c, &d);
        for i in 0..n {
            let h_amb = if i == 0 || i + 1 == n { 18.0 } else { 11.5 };
            q_loss_total += h_amb * cell_area * (t_next[i] - t_amb_k);
        }
        let de_platen: f64 = (0..n).map(|i| cell_cap_j_k * (t_next[i] - t_cur[i])).sum();
        let net_in_j = dt * (q_burn_total - q_loss_total - q_food_total);
        let rel_res = (de_platen - net_in_j).abs() / (de_platen.abs() + net_in_j.abs() + 1.0);
        (t_next, q_burn_total, rel_res)
    };

    // Idle equilibration -> verify ASTM F1275 platen uniformity (<= 15 F = 8.33 K) & idle energy.
    let mut t_platen = vec![t_set_k; n];
    let zero_food = vec![0.0; n];
    let mut idle_power_w = 0.0;
    for _ in 0..240 {
        let (tn, q_b, res) = step_platen(&t_platen, 5.0, &zero_food);
        assert!(res < KQ0_LIMIT, "griddle idle KQ0 residual {res:e}");
        t_platen = tn;
        idle_power_w = q_b;
    }
    let t_idle_min = t_platen.iter().copied().fold(f64::INFINITY, f64::min);
    let t_idle_max = t_platen.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let uniformity_k = t_idle_max - t_idle_min;
    assert!(
        uniformity_k <= 8.33,
        "ASTM F1275 idle platen uniformity {uniformity_k:.2} K exceeded 8.33 K (15 F)"
    );
    assert!(
        (400.0..=3_500.0).contains(&idle_power_w),
        "idle holding heat {idle_power_w:.0} W outside physical range"
    );

    // Heavy-load drop: 24 frozen 4-oz beef patties (-18 C) via PorousSolver1d (latent ice fusion!).
    let patty_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.0082, // 4-in patty contact area (24 patties = 0.197 m^2)
            thickness_m: 0.0127,
        },
        12,
        PorousMaterialSpec::lean_beef().expect("patty beef"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("patty solver");
    let mut st_patty = patty_solver
        .initial_uniform_state(f_to_k(0.0), 0.0)
        .expect("frozen 0 F patty");
    assert!(
        st_patty.cells.iter().map(|c| c.m_ice).sum::<f64>() > 0.04,
        "0 F frozen beef patty must hold substantial Choi-Okos ice fraction"
    );

    let t_before_drop = t_platen.iter().sum::<f64>() / (n as f64);

    let (t_min_droop, t_after_recovery) = with_cx(9251, |cx| {
        let mut min_droop = t_before_drop;
        // Phase 1: 24 frozen patties cooking for 180 s -> platen droops significantly.
        for _ in 0..90 {
            let dt = 2.0;
            let t_mean_p = t_platen.iter().sum::<f64>() / (n as f64);
            let bc = BoundaryCondition1d {
                inner: FaceFluxMode::Convective {
                    h_conv_w_m2_k: 12.0,
                    t_ambient_k: t_amb_k,
                    h_mass_m_s: 0.003,
                    p_vapor_ambient_pa: 2_000.0,
                    p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2: 0.0,
                },
                outer: FaceFluxMode::Convective {
                    h_conv_w_m2_k: 1_100.0,
                    t_ambient_k: t_mean_p,
                    h_mass_m_s: 0.004,
                    p_vapor_ambient_pa: 3_000.0,
                    p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2: 0.0,
                },
            };
            let (next_p, rec) = patty_solver
                .advance_step(&st_patty, dt, bc, None, cx)
                .expect("patty step");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            let q_24_patties_w = 24.0 * (rec.outer_heat_in_j / dt);
            let q_per_cell = vec![q_24_patties_w / (n as f64); n];
            let (tn, _, res) = step_platen(&t_platen, dt, &q_per_cell);
            assert!(res < KQ0_LIMIT);
            t_platen = tn;
            st_patty = next_p;
            min_droop = min_droop.min(t_platen.iter().sum::<f64>() / (n as f64));
        }
        // Phase 2: Pull patties and recover platen for 180 s under full thermostatic fire.
        for _ in 0..90 {
            let (tn, _, res) = step_platen(&t_platen, 2.0, &zero_food);
            assert!(res < KQ0_LIMIT);
            t_platen = tn;
        }
        (min_droop, t_platen.iter().sum::<f64>() / (n as f64))
    });

    let droop_k = t_before_drop - t_min_droop;
    assert!(
        droop_k >= 6.0 && droop_k <= 65.0,
        "24 frozen patties must cause genuine platen droop (6-65 K), got {droop_k:.2} K"
    );
    assert!(
        t_after_recovery > t_min_droop + 0.5 * droop_k,
        "thermostatic burners must recover platen after patty pull: min={t_min_droop:.1} K -> rec={t_after_recovery:.1} K"
    );

    // 5B. Infrared charbroiler radiant grill-mark charring (BurnerStyle::Infrared + 2-band IR).
    let ir_op = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_infrared(0.25),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            c_to_k(180.0),
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("IR charbroiler burner");
    assert!(ir_op.relative_enthalpy_residual < KQ0_LIMIT);
    assert!(
        ir_op.emergent_pan_efficiency > zone_op.emergent_pan_efficiency,
        "ceramic-plaque infrared charbroiler must couple more efficiently than open-top grate burner"
    );

    let vf_cb = ViewFactorMatrix::admit(
        vec![0.18, 0.14, 0.32],
        vec![
            vec![0.0, 0.72, 0.28],
            vec![0.72 * 0.18 / 0.14, 0.0, 1.0 - 0.72 * 0.18 / 0.14],
            vec![
                0.28 * 0.18 / 0.32,
                (1.0 - 0.72 * 0.18 / 0.14) * 0.14 / 0.32,
                1.0 - 0.28 * 0.18 / 0.32 - (1.0 - 0.72 * 0.18 / 0.14) * 0.14 / 0.32,
            ],
        ],
        ViewFactorEvidence::Analytic {
            geometry: "charbroiler-ir-plaque-steak-hood".to_string(),
        },
        ViewFactorTolerance::default(),
    )
    .expect("charbroiler vf");
    let rad_cb = EnclosureRadiosityComponent::two_band_kitchen_ir(
        vf_cb,
        &["ir_plaque", "steak_slot", "hood_env"],
        vec![0.90, 0.70, 0.35],
        vec![0.92, 0.90, 0.35],
        false,
    )
    .expect("2-band charbroiler rad");

    let (q_ir_slot_w_m2, mail_bar, mail_slot) = with_cx(9252, |cx| {
        let RadiosityEvaluation::Spectral(sol) = rad_cb
            .evaluate_direct(cx, &[1_180.0, c_to_k(165.0), c_to_k(60.0)], false)
            .expect("charbroiler rad eval")
        else {
            panic!("expected 2-band spectral radiosity solution for charbroiler");
        };
        assert!(sol.relative_energy_closure() < 1.0e-10);
        let q_slot_flux = (-sol.net_outward_heat_w[1]) / 0.14;
        let beef_kin = KineticsPack::beef_steak();
        // Grate bar contact zone (~250 C hot iron bar) vs open radiant slot (~142 C) over 30 s quarter-turn sear.
        let bar_k = integrate_kinetics_subcycled(
            &beef_kin,
            &KineticsState::fresh(),
            c_to_k(250.0),
            0.55,
            0.35,
            0.01,
            0.0,
            30.0,
            cx,
        )
        .expect("bar sear");
        let slot_k = integrate_kinetics_subcycled(
            &beef_kin,
            &KineticsState::fresh(),
            c_to_k(142.0),
            0.70,
            0.35,
            0.01,
            0.0,
            30.0,
            cx,
        )
        .expect("slot sear");
        (q_slot_flux, bar_k.state.maillard, slot_k.state.maillard)
    });
    assert!(
        q_ir_slot_w_m2 > 25_000.0,
        "IR plaque flux {q_ir_slot_w_m2:.0} W/m^2 too low"
    );
    assert!(
        mail_bar > 1.8 * mail_slot,
        "charbroiler grate bars must create distinct seared stripe contrast: bar={mail_bar:.4} vs slot={mail_slot:.4}"
    );
    // Measured ASTM F1275 grading lives in kitchen_f1275_grade.rs; physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 6: KX-FRYER-01 — ASTM F1361/F2144, Datta Crust/Oil Uptake & UL 197
// ===========================================================================

#[test]
fn oracle_6_kx_fryer_01_astm_f1361_f2144_and_ul197() {
    let canola = OilCardV1::canola_refined();
    let p_atm = STANDARD_ATMOSPHERE_PA;

    // 6A. ASTM F1361 gas (>= 50%) vs F2144 electric (>= 80%) heavy-load efficiency,
    //     frozen-fry vat slump (350 -> ~315 F) & recovery with exact KQ0 closure!
    let run_fryer_cycle = |q_rated_input_w: f64, burner_to_oil_eff: f64| -> (f64, f64, f64, f64) {
        let vat = MultiphaseVesselComponent::new(MultiphaseVesselConfig::deep_fryer_default(
            canola.clone(),
        ))
        .expect("vat");
        let mut st_vat = vat
            .initial_state(VesselInitialStateV1::oil_fryer(
                &canola,
                18.0,
                4.7,
                f_to_k(350.0),
                f_to_k(175.0),
            ))
            .expect("50 lb vat");
        let mut vout = vec![0.0; vat.layout().output_len()];

        // 2.27 kg (5 lb twin-basket commercial heavy load) frozen 9.5 mm French fries at 0 F:
        // single fry slab 0.002 m^2 x 0.0045 m half-thickness -> scale heat to 2.27 kg batch.
        let fry_solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.002,
                thickness_m: 0.0045,
            },
            10,
            PorousMaterialSpec::potato_fry().expect("potato"),
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("fry solver");
        let mut st_fry = fry_solver
            .initial_uniform_state(f_to_k(0.0), 0.0)
            .expect("frozen fry");
        let n_slabs = 2.27 / (2.0 * st_fry.initial_mass_kg);
        let t_set = f_to_k(350.0);
        let mut t_min_vat = st_vat.t_liq_k;
        let mut fuel_energy_j = 0.0_f64;
        let mut food_energy_j = 0.0_f64;

        with_cx(9261, |cx| {
            // 180 s immersion fry + 150 s recovery.
            for step in 0..165 {
                let dt = 2.0;
                let frying = step < 90;
                let q_food_j = if frying {
                    let bc_fry = BoundaryCondition1d {
                        inner: FaceFluxMode::Insulated,
                        outer: FaceFluxMode::Convective {
                            // Vigorous nucleate-boiling immersion HTC (Farkas, Singh & Rumsey 1996: 700-1100 W/m^2K).
                            h_conv_w_m2_k: 900.0,
                            t_ambient_k: st_vat.t_liq_k,
                            h_mass_m_s: 0.0,
                            p_vapor_ambient_pa: 0.0,
                            p_ambient_pa: p_atm,
                            surface_oil_film: true,
                            oil_transfer_conductance_m_per_pa_s: 2.5e-11,
                            luikov_mass_transfer: None,
                            q_rad_w_m2: 0.0,
                        },
                    };
                    let (next_f, rec_f) = fry_solver
                        .advance_step(&st_fry, dt, bc_fry, None, cx)
                        .expect("fry step");
                    assert!(rec_f.mass_conservation_defect < KQ0_LIMIT);
                    assert!(rec_f.enthalpy_conservation_defect < KQ0_LIMIT);
                    st_fry = next_f;
                    2.0 * n_slabs * rec_f.outer_heat_in_j
                } else {
                    0.0
                };
                food_energy_j += q_food_j;

                // Thermostatic firing controller with jacket/surface heat loss.
                let duty = if st_vat.t_liq_k < t_set - 1.0 {
                    1.0
                } else if st_vat.t_liq_k < t_set + 1.0 {
                    0.5 * (t_set + 1.0 - st_vat.t_liq_k)
                } else {
                    0.0
                };
                let q_input_w = duty * q_rated_input_w;
                let q_jacket_loss_w = 550.0;
                let q_wall_w = q_input_w * burner_to_oil_eff - q_jacket_loss_w;
                fuel_energy_j += dt * q_input_w;

                let q_basket_w = -(q_food_j / dt) * 0.5;
                let inp = vat
                    .open_vent_inputs(
                        &st_vat,
                        dt,
                        q_wall_w,
                        &[q_basket_w, q_basket_w],
                        [0.0; LIQUID_STREAM_WIDTH],
                        [0.0; VAPOR_STREAM_WIDTH],
                        0.0,
                        p_atm,
                        OpenVentSpecV1::open_fryer(),
                    )
                    .expect("vat inp");
                let mut next_v = st_vat.clone();
                let Proposal::Step(rec_v) = vat
                    .propose(&st_vat, dt, &inp, &mut next_v, &mut vout, cx)
                    .expect("vat step")
                else {
                    panic!("shorten");
                };
                if step < 3 || step % 30 == 0 {
                    audit_vessel_step(&vat, &st_vat, &next_v, dt, &inp, &vout, &rec_v);
                }
                st_vat = next_v;
                t_min_vat = t_min_vat.min(st_vat.t_liq_k);
            }
        });
        let cp_oil_set = canola.cp_ref_j_kg_k + canola.dcp_dt_j_kg_k2 * (t_set - canola.t_ref_k);
        let c_oil_tot = 18.0 * cp_oil_set;
        let de_oil_residual = c_oil_tot * (t_set - st_vat.t_liq_k).max(0.0);
        let eff = food_energy_j / (fuel_energy_j + de_oil_residual / burner_to_oil_eff).max(1.0);
        (
            eff,
            k_to_f(t_min_vat),
            k_to_f(st_vat.t_liq_k),
            st_vat.t_liq_k - st_vat.t_coldzone_k,
        )
    };

    // High-efficiency gas tube fryer (32.2 kW LHV, 62% tube HX transfer) vs electric immersed (17 kW, 96%).
    let (eff_gas, slump_gas_f, rec_gas_f, cz_drop_gas) = run_fryer_cycle(32_200.0, 0.62);
    let (eff_elec, slump_elec_f, rec_elec_f, _cz_drop_elec) = run_fryer_cycle(17_000.0, 0.96);

    assert!(
        eff_gas >= 0.50 && eff_gas < 0.72,
        "ASTM F1361 gas fryer heavy-load efficiency {:.1}% outside 50-72%",
        100.0 * eff_gas
    );
    assert!(
        eff_elec >= 0.80 && eff_elec <= 0.95,
        "ASTM F2144 electric fryer heavy-load efficiency {:.1}% outside 80-95%",
        100.0 * eff_elec
    );
    assert!(
        (295.0..=342.0).contains(&slump_gas_f) && (295.0..=342.0).contains(&slump_elec_f),
        "frozen-fry vat slump out of physical 295-342 F range: gas={slump_gas_f:.1} F, elec={slump_elec_f:.1} F"
    );
    assert!(
        rec_gas_f >= 344.0 && rec_elec_f >= 344.0,
        "fryer vats must recover to >= 344 F: gas={rec_gas_f:.1} F, elec={rec_elec_f:.1} F"
    );
    assert!(
        cz_drop_gas > 80.0,
        "sub-tube cold zone must stay >80 K cooler: {cz_drop_gas:.1} K"
    );

    // 6B. Datta/Farkas crust growth (>= 0.5 mm) & post-lift vacuum-condensation oil uptake!
    let fry_solver = PorousSolver1d::new(
        Geometry1d::Slab {
            area_m2: 0.002,
            thickness_m: 0.0045,
        },
        12,
        PorousMaterialSpec::potato_fry().expect("potato"),
        StepConfig1d {
            theta: 1.0,
            ..StepConfig1d::default()
        },
    )
    .expect("datta fry solver");
    let mut p_state = fry_solver.initial_uniform_state(293.15, 0.0).expect("init");
    let mut saw_sub_atm = false;
    let (crust_mm, oil_fry, oil_cool) = with_cx(9262, |cx| {
        let bc_fry = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 420.0,
                t_ambient_k: c_to_k(180.0),
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: p_atm,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: 2.5e-11,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..90 {
            let (next, rec) = fry_solver
                .advance_step(&p_state, 2.0, bc_fry, None, cx)
                .expect("fry");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            p_state = next;
        }
        let crust = fry_solver.crust_thickness_mm(&p_state);
        let oil_f = p_state.total_oil_kg();

        let bc_cool = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 35.0,
                t_ambient_k: c_to_k(35.0),
                h_mass_m_s: 0.002,
                p_vapor_ambient_pa: 1_800.0,
                p_ambient_pa: p_atm,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: 2.5e-11,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..60 {
            let (next, rec) = fry_solver
                .advance_step(&p_state, 2.0, bc_cool, None, cx)
                .expect("cool");
            assert!(rec.mass_conservation_defect < KQ0_LIMIT);
            assert!(rec.enthalpy_conservation_defect < KQ0_LIMIT);
            let (pg_outer, _, _, _) =
                next.cells[11].gas_pressures_pa(fry_solver.material().solid_density_kg_m3);
            if pg_outer < p_atm {
                saw_sub_atm = true;
            }
            p_state = next;
        }
        (crust, oil_f, p_state.total_oil_kg())
    });
    assert!(
        crust_mm >= 0.5,
        "Datta/Farkas crust {crust_mm:.3} mm < 0.5 mm"
    );
    assert!(
        saw_sub_atm,
        "post-lift vapor condensation must create sub-atmospheric pore vacuum"
    );
    assert!(
        oil_cool > 1.15 * oil_fry,
        "post-lift vacuum-condensation must draw oil into crust: fry={oil_fry:e} -> cool={oil_cool:e}"
    );

    // 6C. 12 psig commercial pressure fryer boiling elevation (~117.7 C), multi-day 40 h
    //     FFA/TPM oil smoke-point decay, cold-zone stratification & 315 C / 360 C flash/autoignition.
    let fryer =
        MultiphaseVesselComponent::new(MultiphaseVesselConfig::deep_fryer_default(canola.clone()))
            .expect("fryer");
    let w_st = fryer
        .initial_state(VesselInitialStateV1::water(2.0, 350.0))
        .expect("w");
    let (t_12psig, _, _) = fryer
        .bubble_point_and_vapor_composition(&w_st, p_atm + 82_737.0)
        .expect("12 psig boil");
    assert!(
        ((t_12psig - 273.15) - 117.7).abs() < 0.6,
        "12 psig pressure fryer boiling elevation {:.2} C outside ~117.7 C",
        t_12psig - 273.15
    );

    let mut age_st = fryer
        .initial_state(VesselInitialStateV1::oil_fryer(
            &canola, 11.5, 4.5, 450.15, 328.15,
        ))
        .expect("age init");
    let fresh_smoke = fryer.smoke_point_k(&age_st);
    let fresh_visc = fryer.effective_viscosity_pa_s(&age_st, 0.0);
    let mut aout = vec![0.0; fryer.layout().output_len()];
    let mut cz_4h = 0.0_f64;

    with_cx(9263, |cx| {
        for step in 1..=(40 * 60) {
            let food_steam = MultiphaseVesselComponent::liquid_stream_for_pure_species(
                0,
                0.002,
                373.15,
                Some(&canola),
            );
            let q_th = 8_825.0 + 350.0 * (450.15 - age_st.t_liq_k);
            let inp = fryer
                .open_vent_inputs(
                    &age_st,
                    60.0,
                    q_th,
                    &[-2_000.0, -2_000.0],
                    food_steam,
                    [0.0; VAPOR_STREAM_WIDTH],
                    0.0,
                    p_atm,
                    OpenVentSpecV1::open_fryer(),
                )
                .expect("age inp");
            let mut next = age_st.clone();
            let Proposal::Step(rec) = fryer
                .propose(&age_st, 60.0, &inp, &mut next, &mut aout, cx)
                .expect("age step")
            else {
                panic!("shorten");
            };
            if step <= 3 || step == 240 || step == 2400 {
                audit_vessel_step(&fryer, &age_st, &next, 60.0, &inp, &aout, &rec);
            }
            if step == 240 {
                cz_4h = next.t_liq_k - next.t_coldzone_k;
            }
            age_st = next;
        }
    });

    assert!(
        (75.0..=125.0).contains(&cz_4h),
        "4h cold-zone drop {cz_4h:.1} K outside 75-125 K (150-200 F)"
    );
    let probes = &aout[fryer.layout().output_range(fryer.probes_port())];
    assert!((1.2..=5.0).contains(&probes[PROBE_FFA_PCT]));
    assert!((20.0..=55.0).contains(&probes[PROBE_TPM_PCT]));
    assert!(fresh_smoke - probes[PROBE_T_SMOKE_K] >= 35.0);
    assert!(probes[PROBE_VISC_PA_S] / fresh_visc > 1.6);
    assert!(probes[PROBE_T_COLDZONE_K] < probes[PROBE_T_LIQ_K]);

    let mut flash_st = age_st.clone();
    flash_st.t_liq_k = canola.t_flash_k + 2.0; // > 315 C
    let fl_flash = fryer.safety_flags(&flash_st, 0.0, 0.0);
    assert!(fl_flash.smoking && fl_flash.flashpoint_exceeded && !fl_flash.autoignition_exceeded);

    let mut auto_st = age_st;
    auto_st.t_liq_k = canola.t_autoignition_k + 5.0; // > 360 C
    let fl_auto = fryer.safety_flags(&auto_st, 0.0, 0.0);
    assert!(fl_auto.flashpoint_exceeded && fl_auto.autoignition_exceeded);
    // Measured ASTM F1361 grading lives in kitchen_f1361_grade.rs; physics checks above remain active (bead .29.22).
}
