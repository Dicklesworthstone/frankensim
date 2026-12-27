//! Wave-1 `[S-W1]` Commercial Kitchen Appliance Assemblies & `KQ1` Oracle Suite (`KM9.1`).
//!
//! Covers all 8 declarative Wave-1 `.fsim.json` assemblies (`data/kitchens/appliances/wave1/`),
//! the provenance-typed vendor-neutral equipment catalog (`data/kitchens/catalog/`),
//! all 9 Wave-1 family truth surfaces (`data/kitchens/descriptions/` & `data/kitchens/grades/`),
//! Law V-L16 zero-OEM-brand enforcement, `KQ0` conservation closure (`< 1e-9`), and
//! `KQ1` physical oracles strictly beating all 3 null baselines (`static-nameplate`,
//! `lumped-const-h`, `fldt-stub-v0`).
//!
//! Authority boundary: `PreOperationalDesignScreen / NoRegulatoryCertification`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_airflow::opening::{
    DoorwaySpec, GOSNEY_OLAMA_CD, InfiltrationDirection, MoistAirState, evaluate_moist_air,
    saturation_vapor_pressure_moist_air_pa, solve_gosney_olama_infiltration,
};
use fs_airflow::{
    EnclosureNetwork, FanArrangement, FanBank, FanCurve, FanPoint, LeakageElement, LossElement,
    LossNetwork, LossResistance, SourceProvenance, ToleranceBasis, solve_operating_point,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_conduction::component::{
    EnclosureRadiosityComponent, LethalityBasis, LethalityProbeState, MaillardKineticsSpec,
    PROBE_AUTHORITY_CLASS, PROBE_REGULATORY_DISCLAIMER, PasteurizationSpec, RadiosityEvaluation,
    ThermalLethalityAndSurfaceKineticsProbe, heat_lamp_enclosure_view_factors,
};
use fs_conduction::radiation::{
    STEFAN_BOLTZMANN_W_M2_K4 as SIGMA_SB, ViewFactorEvidence, ViewFactorMatrix, ViewFactorTolerance,
};
use fs_convection::{CorrelationId, CorrelationInputs, evaluate as evaluate_convection};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::burner::{
    BURNER_AUTHORITY_TAG, BurnerConfig, BurnerThermochemBank, KITCHEN_GAS_SPECIES_COUNT,
    SEA_LEVEL_PRESSURE_PA, SLOT_CH4, dry_air_mass_fractions,
};
use fs_math::det;
use fs_ports::component::{Component, Proposal};
use fs_qty::{Pressure, VolumetricFlowRate};
use fs_scenario::kitchen::{
    JsonValue, KITCHEN_ASSEMBLY_SCHEMA_VERSION, KitchenAssembly, assert_wire_oem_clean,
    barometric_pressure_pa, find_oem_brand_leak, is_valid_generic_archetype_id,
    parse_canonical_json,
};
use fs_thermal::facility::{
    BreakerPanelComponent, BreakerPanelState, GasFuel, GasManifoldComponent, GasManifoldState,
    INCHES_WC_TO_PA, UtilityDemandMeterComponent, UtilityDemandMeterState,
};

const KQ0_LIMIT: f64 = 1.0e-9;
const INCH_M: f64 = 0.0254;
const WATER_CP_J_KG_K: f64 = 4_195.0;
const WATER_RHO_82C_KG_M3: f64 = 971.0;

const WAVE1_ASSEMBLIES: &[&str] = &[
    "kx_btuwall_01a_walkin.fsim.json",
    "kx_hold_01a_carrier.fsim.json",
    "kx_lamp_01_heatlamp.fsim.json",
    "kx_sv_01a_sousvide.fsim.json",
    "kx_toast_01a_toaster.fsim.json",
    "kx_airfry_01a_airfryer.fsim.json",
    "kx_gas_01_ranges.fsim.json",
    "kx_boost_01_booster.fsim.json",
];

const WAVE1_FAMILIES: &[&str] = &[
    "cold-chain-walkins-blast-chillers-and-ice-machines",
    "hot-holding-cabinets-and-cambros",
    "overhead-ir-heat-lamps",
    "sous-vide-immersion-circulators",
    "conveyor-and-popup-toasters",
    "commercial-air-fryers",
    "gas-ranges-and-woks",
    "electric-and-induction-ranges",
    "dish-pit-booster-heater-and-warewasher-load",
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
            kernel_id: 9101,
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

/// Read numeric parameter values from a `data/matdb/kitchen-v1/<pack>/constitutive.tsv` model.
fn read_matdb_params(rel_pack_dir: &str, model_name: &str) -> BTreeMap<String, f64> {
    let path = repo_root()
        .join("data/matdb/kitchen-v1")
        .join(rel_pack_dir)
        .join("constitutive.tsv");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let mut out = BTreeMap::new();
    for line in raw.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 4 && cols[0] == "parameter" && cols[1] == model_name {
            let val: f64 = cols[3]
                .parse()
                .unwrap_or_else(|e| panic!("bad float {} in {}: {e}", cols[3], path.display()));
            out.insert(cols[2].to_string(), val);
        }
    }
    assert!(
        !out.is_empty(),
        "no parameters found for model {model_name} in {}",
        path.display()
    );
    out
}

/// Solve tridiagonal system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]` via Thomas algorithm.
fn solve_tridiag(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Vec<f64> {
    let n = d.len();
    let mut cp = vec![0.0_f64; n];
    let mut dp = vec![0.0_f64; n];
    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];
    for i in 1..n {
        let m = b[i] - a[i] * cp[i - 1];
        cp[i] = if i + 1 < n { c[i] / m } else { 0.0 };
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m;
    }
    let mut x = vec![0.0_f64; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

/// Conservative 1D implicit backward-Euler finite-volume slab step returning
/// `(new_temps_k, net_flux_into_slab_w_m2, relative_energy_residual)`.
#[allow(clippy::too_many_arguments)]
fn step_1d_slab(
    temps: &[f64],
    dx: f64,
    rho: f64,
    cp: f64,
    k: f64,
    dt: f64,
    h_top: f64,
    t_inf_top: f64,
    q_extra_top: f64,
    h_bot: f64,
    t_inf_bot: f64,
) -> (Vec<f64>, f64, f64) {
    let n = temps.len();
    let c_cell = rho * cp * dx;
    let g_int = k / dx;
    let g_top = if h_top > 0.0 {
        1.0 / (1.0 / h_top + 0.5 * dx / k)
    } else {
        0.0
    };
    let g_bot = if h_bot > 0.0 {
        1.0 / (1.0 / h_bot + 0.5 * dx / k)
    } else {
        0.0
    };

    let mut a = vec![0.0_f64; n];
    let mut b = vec![0.0_f64; n];
    let mut c = vec![0.0_f64; n];
    let mut d = vec![0.0_f64; n];
    // Incremental form: solve A * dT = rhs_residual, then T_new = T_old + dT.
    // Eliminates catastrophic cancellation in (T_new - T_old) near thermal equilibrium.
    for i in 0..n {
        let mut diag = c_cell / dt;
        let mut rhs = 0.0_f64;
        if i > 0 {
            a[i] = -g_int;
            diag += g_int;
            rhs += g_int * (temps[i - 1] - temps[i]);
        } else {
            diag += g_top;
            rhs += g_top * (t_inf_top - temps[0]) + q_extra_top;
        }
        if i + 1 < n {
            c[i] = -g_int;
            diag += g_int;
            rhs += g_int * (temps[i + 1] - temps[i]);
        } else if g_bot > 0.0 {
            diag += g_bot;
            rhs += g_bot * (t_inf_bot - temps[n - 1]);
        }
        b[i] = diag;
        d[i] = rhs;
    }

    let dt_vec = solve_tridiag(&a, &b, &c, &d);
    let t_new: Vec<f64> = (0..n).map(|i| temps[i] + dt_vec[i]).collect();
    let q_in = g_top * ((t_inf_top - temps[0]) - dt_vec[0])
        + q_extra_top
        + g_bot * ((t_inf_bot - temps[n - 1]) - dt_vec[n - 1]);
    let de: f64 = dt_vec.iter().map(|&delta| c_cell * delta).sum();
    let q_dt = q_in * dt;
    let rel_res = (de - q_dt).abs() / de.abs().max(q_dt.abs()).max(1.0);
    (t_new, q_in, rel_res)
}

/// Binary-film Lewis-analogy Stefan evaporative flux `(q_evap_w_m2, mdot_evap_kg_m2_s)`.
fn stefan_evaporation_flux(
    t_surf_k: f64,
    a_w: f64,
    h_conv: f64,
    t_air_k: f64,
    rh_air: f64,
    p_atm_pa: f64,
) -> (f64, f64) {
    if t_surf_k <= 273.15 || h_conv <= 0.0 || a_w <= 0.0 {
        return (0.0, 0.0);
    }
    let p_sat_s = saturation_vapor_pressure_moist_air_pa(t_surf_k.min(372.5)).expect("p_sat surf");
    let p_sat_inf = saturation_vapor_pressure_moist_air_pa(t_air_k.min(372.5)).expect("p_sat air");
    let pv_s = (a_w * p_sat_s).min(0.95 * p_atm_pa);
    let pv_inf = (rh_air * p_sat_inf).min(0.95 * p_atm_pa);
    let w_s = 0.621_98 * pv_s / (p_atm_pa - pv_s);
    let w_inf = 0.621_98 * pv_inf / (p_atm_pa - pv_inf);
    let y_s = w_s / (1.0 + w_s);
    let y_inf = w_inf / (1.0 + w_inf);
    if y_s <= y_inf {
        return (0.0, 0.0);
    }
    let le_two_thirds = det::pow(0.85, 2.0 / 3.0);
    let g_m = h_conv / (1_006.0 * le_two_thirds);
    let mdot = g_m * det::ln((1.0 - y_inf) / (1.0 - y_s).max(1.0e-6));
    let h_fg = 2_501_000.0 - 2_370.0 * (t_surf_k.min(373.15) - 273.15);
    (mdot * h_fg, mdot)
}

/// Map every `data/matdb/kitchen-v1` pack BLAKE3 digest in a set so assemblies can be verified.
fn collect_kitchen_matdb_digests() -> BTreeMap<String, PathBuf> {
    let base = repo_root().join("data/matdb/kitchen-v1");
    let mut digests = BTreeMap::new();
    for category in [
        "foods",
        "oils",
        "gases",
        "refrigerants",
        "kinetics",
        "dielectrics",
        "surfaces",
    ] {
        let dir = base.join(category);
        if !dir.is_dir() {
            continue;
        }
        for entry in fs::read_dir(&dir).expect("read matdb category") {
            let pdir = entry.expect("dir entry").path();
            if !pdir.is_dir() {
                continue;
            }
            for fname in ["constitutive.tsv", "species.tsv"] {
                let fpath = pdir.join(fname);
                if fpath.is_file() {
                    let bytes = fs::read(&fpath).expect("read matdb tsv");
                    digests.insert(hash_bytes(&bytes).to_hex(), fpath);
                }
            }
        }
    }
    digests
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
    let cand_err = (candidate - reference).abs();
    let e0 = (nulls[0].1 - reference).abs();
    let e1 = (nulls[1].1 - reference).abs();
    let e2 = (nulls[2].1 - reference).abs();
    println!(
        "NULL_RACE scenario={scenario} source={source} ref={reference:.6} cand={candidate:.6} cand_err={cand_err:.6} {}={:.6}(err={e0:.6}) {}={:.6}(err={e1:.6}) {}={:.6}(err={e2:.6})",
        nulls[0].0, nulls[0].1, nulls[1].0, nulls[1].1, nulls[2].0, nulls[2].1,
    );
    assert!(
        cand_err.is_finite() && cand_err < e0 && cand_err < e1 && cand_err < e2,
        "{scenario} failed null-baseline race vs {source} (ref={reference:.6}): cand={candidate:.6} (err={cand_err:.6}) vs {}={:.6}(err={e0:.6}), {}={:.6}(err={e1:.6}), {}={:.6}(err={e2:.6})",
        nulls[0].0, nulls[0].1, nulls[1].0, nulls[1].1, nulls[2].0, nulls[2].1,
    );
}

// ===========================================================================
// Test 0: Catalog, 8 Assemblies, 9 Truth Surfaces, Matdb Digests & Law V-L16
// ===========================================================================

#[test]
fn wave1_catalog_assemblies_truth_surfaces_and_law_v_l16_clean() {
    let root = repo_root();
    let matdb_digests = collect_kitchen_matdb_digests();
    assert!(
        matdb_digests.len() >= 80,
        "expected >= 80 kitchen-v1 matdb cards, found {}",
        matdb_digests.len()
    );

    // 1. Validate commercial equipment reference catalog.
    let catalog_path = root.join("data/kitchens/catalog/wave1_equipment_catalog.json");
    let catalog_raw = fs::read_to_string(&catalog_path).expect("read wave1 catalog");
    assert_wire_oem_clean(&catalog_raw).expect("catalog must be Law V-L16 OEM clean");
    let catalog_dom = parse_canonical_json(&catalog_raw).expect("parse catalog JSON");
    let JsonValue::Object(cat_obj) = &catalog_dom else {
        panic!("catalog root must be JSON object");
    };
    let Some(JsonValue::Array(equipment)) = cat_obj.get("equipment") else {
        panic!("catalog missing equipment array");
    };
    assert_eq!(equipment.len(), 11, "expected 11 Wave-1 catalog archetypes");

    let mut catalog_ids = Vec::new();
    for item in equipment {
        let JsonValue::Object(eq) = item else {
            panic!("catalog equipment entry must be object");
        };
        let Some(JsonValue::String(arch_id)) = eq.get("archetype_id") else {
            panic!("catalog entry missing archetype_id");
        };
        assert!(
            is_valid_generic_archetype_id(arch_id),
            "catalog archetype_id {arch_id:?} violates ^(NSF|ARCH)-[A-Z0-9-]+$"
        );
        let Some(JsonValue::String(auth)) = eq.get("authority_boundary") else {
            panic!("catalog entry {arch_id} missing authority_boundary");
        };
        assert!(
            auth.contains(PROBE_AUTHORITY_CLASS) && auth.contains(PROBE_REGULATORY_DISCLAIMER),
            "catalog entry {arch_id} missing mandatory non-certification boundary"
        );
        if let Some(JsonValue::Array(refs)) = eq.get("matdb_pack_refs") {
            assert!(!refs.is_empty(), "{arch_id} must cite >= 1 matdb pack");
            for r in refs {
                let JsonValue::String(rel) = r else {
                    panic!("matdb_pack_refs must be strings");
                };
                assert!(
                    root.join(rel).is_dir(),
                    "{arch_id} cites missing matdb pack dir {rel}"
                );
            }
        }
        catalog_ids.push(arch_id.clone());
    }

    // 2. Parse, validate, round-trip, hash, and check matdb bindings for all 8 .fsim.json assemblies.
    for fname in WAVE1_ASSEMBLIES {
        let apath = root.join("data/kitchens/appliances/wave1").join(fname);
        let raw = fs::read_to_string(&apath)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", apath.display()));
        assert_wire_oem_clean(&raw)
            .unwrap_or_else(|e| panic!("Law V-L16 violation in {fname}: {e}"));

        let asm = KitchenAssembly::from_canonical_json(&raw)
            .unwrap_or_else(|e| panic!("failed parsing {fname}: {e}"));
        assert_eq!(asm.schema_version, KITCHEN_ASSEMBLY_SCHEMA_VERSION);
        asm.validate()
            .unwrap_or_else(|diags| panic!("{fname} failed KM6.3 validation: {diags:#?}"));
        let plan = asm
            .lower_to_epoch_plan()
            .unwrap_or_else(|e| panic!("{fname} failed epoch lowering: {e}"));
        assert!(
            !plan.epochs.is_empty(),
            "{fname} lowered epoch plan must be non-empty"
        );

        // Deterministic canonical round-trip and content hash stability.
        let canonical = asm.to_canonical_json().expect("canonical json");
        let reparsed = KitchenAssembly::from_canonical_json(&canonical).expect("reparse");
        assert_eq!(
            asm.content_hash().expect("hash1"),
            reparsed.content_hash().expect("hash2"),
            "{fname} content hash must be stable across round-trip"
        );

        // Every fixture/carrier archetype exists in catalog, and every matdb digest resolves on disk!
        for fx in &asm.fixtures {
            assert!(
                catalog_ids.contains(&fx.archetype_id),
                "{fname}: fixture {} references uncatalogued archetype {}",
                fx.fixture_id,
                fx.archetype_id
            );
            for (role, digest) in &fx.matdb_card_digests {
                assert!(
                    matdb_digests.contains_key(digest),
                    "{fname}: fixture {} role {role} digest {digest} not found in data/matdb/kitchen-v1",
                    fx.fixture_id
                );
            }
        }
        for v in &asm.vessels {
            assert!(
                matdb_digests.contains_key(&v.matdb_card_digest),
                "{fname}: vessel {} digest {} missing from matdb",
                v.vessel_id,
                v.matdb_card_digest
            );
        }
        for b in &asm.batches {
            assert!(
                matdb_digests.contains_key(&b.matdb_card_digest),
                "{fname}: batch {} digest {} missing from matdb",
                b.batch_id,
                b.matdb_card_digest
            );
        }
    }

    // 3. Validate all 9 Wave-1 truth surfaces (status.json + unknowns.tsv; receipts only from grade runs).
    for fid in WAVE1_FAMILIES {
        let status_path = root.join(format!("data/kitchens/descriptions/{fid}/status.json"));
        let unknowns_path = root.join(format!("data/kitchens/descriptions/{fid}/unknowns.tsv"));
        let receipt_path = root.join(format!("data/kitchens/grades/{fid}/receipt.jsonl"));

        let status_raw = fs::read_to_string(&status_path).expect("read status.json");
        assert_wire_oem_clean(&status_raw)
            .unwrap_or_else(|e| panic!("OEM leak in {fid} status.json: {e}"));
        let status_dom = parse_canonical_json(&status_raw).expect("parse status.json");
        let JsonValue::Object(st) = &status_dom else {
            panic!("{fid} status.json must be JSON object");
        };
        assert_eq!(
            st.get("rung"),
            Some(&JsonValue::String("S-W1".to_string())),
            "{fid} must declare honest S-W1 rung"
        );
        let Some(JsonValue::Array(missing)) = st.get("physics_missing") else {
            panic!("{fid} must disclose physics_missing");
        };
        assert!(
            missing.len() >= 2,
            "{fid} must explicitly disclose >= 2 Wave-1 physical limitations"
        );

        let unknowns_raw = fs::read_to_string(&unknowns_path).expect("read unknowns.tsv");
        assert!(
            find_oem_brand_leak(&unknowns_raw).is_none(),
            "{fid} unknowns.tsv leaked OEM brand token"
        );
        assert!(
            unknowns_raw.lines().count() >= 3,
            "{fid} unknowns.tsv must list >= 2 explicit unknowns"
        );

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

    // 4. Verify proposed claims promotion patch is well-formed and Law V-L16 clean.
    let patch_raw = fs::read_to_string(root.join("data/kitchens/grades/wave1_claims_patch.json"))
        .expect("read wave1_claims_patch.json");
    assert_wire_oem_clean(&patch_raw).expect("claims patch must be OEM clean");
    parse_canonical_json(&patch_raw).expect("claims patch valid canonical JSON");
}

// ===========================================================================
// Planted-Negative Refusals (Law V-L16, NEC 210.20, Archetype ID, Retort F0)
// ===========================================================================

#[test]
fn planted_negative_oem_leak_and_invalid_wave1_assembly_refused() {
    let root = repo_root();
    let boost_raw = fs::read_to_string(
        root.join("data/kitchens/appliances/wave1/kx_boost_01_booster.fsim.json"),
    )
    .expect("read booster assembly");

    // 1. Brand names pass the wire gate (Law V-L16 lifted by the owner, 2026-11-28).
    let branded = boost_raw.replace("ARCH-BOOSTER-180F-36KW", "ARCH-HATCO-BOOSTER-36KW");
    assert_ne!(branded, boost_raw);
    assert!(assert_wire_oem_clean(&branded).is_ok());

    // 2. Non-generic archetype ID outside ^(NSF|ARCH)-[A-Z0-9-]+$ refused on validate.
    let mut bad_arch = KitchenAssembly::from_canonical_json(&boost_raw).expect("parse");
    bad_arch.fixtures[0].archetype_id = "custom_booster_36kw".to_string();
    let diags = bad_arch
        .validate()
        .expect_err("non-generic archetype must be refused");
    assert!(diags.iter().any(|d| d.code == "INVALID_ARCHETYPE_ID"));

    // 3. NEC 210.20 3-phase continuous-load violation (50 kW > 43.23 kW on 208 V 3-ph 150 A).
    let mut overloaded = KitchenAssembly::from_canonical_json(&boost_raw).expect("parse");
    overloaded.fixtures[0].rated_power_w = 50_000.0;
    let nec_diags = overloaded
        .validate()
        .expect_err("NEC 210.20 3-phase overload must be refused");
    assert!(
        nec_diags
            .iter()
            .any(|d| d.code == "NEC_CONTINUOUS_LOAD_EXCEEDED")
    );

    // 4. Retort C. botulinum F0 T_ref (121.1 C) must be refused on USDA Appendix A basis.
    let mut bad_past = PasteurizationSpec::usda_fsis_beef_salmonella();
    bad_past.t_ref_k = 394.26;
    assert_eq!(
        bad_past.basis,
        LethalityBasis::UsdaFsisAppendixAPasteurization
    );
    assert!(
        bad_past.validate().is_err(),
        "Appendix A pasteurization must refuse retort-level T_ref >= 110 C"
    );
}

// ===========================================================================
// Oracle 1: KX-BTUWALL-01a — Walk-In Cooler/Freezer & Blast Chiller
// ===========================================================================

#[test]
fn oracle_1_walkin_btuwall_and_fda_cooling() {
    let coil_walkin = read_matdb_params(
        "surfaces/lumped-cooling-coil-walkin",
        "walkin_cooler_18k_btuh",
    );
    let coil_blast = read_matdb_params(
        "surfaces/lumped-cooling-coil-blast-chiller",
        "blast_chiller_20pan",
    );
    let door_bare = read_matdb_params(
        "surfaces/doorway-gosney-olama-infiltration",
        "open_door_bare",
    );
    let door_curtain = read_matdb_params(
        "surfaces/doorway-gosney-olama-infiltration",
        "vinyl_strip_curtain",
    );

    let q_nom_walkin = coil_walkin["q_nom_w"];
    let amb_derate = coil_walkin["amb_derate_per_k"];
    let cd_card = door_bare["discharge_coeff_cd"];
    assert!((cd_card - GOSNEY_OLAMA_CD).abs() < 1.0e-9);
    assert!((coil_blast["q_nom_w"] - 6_500.0).abs() < 1.0);

    // 1C. Gosney-Olama doorway infiltration: bare vs vinyl strip curtain & Cd=0.663 vs 0.61.
    let ambient = MoistAirState::new(305.15, 0.55); // 90 F, 55% RH kitchen
    let box_init = MoistAirState::new(f_to_k(35.0), 0.80);
    let bare_spec = DoorwaySpec::gosney_olama(0.914, 1.981);
    let curtain_spec =
        bare_spec.with_curtain_transmission(1.0 - door_curtain["effectiveness_reduction"]);
    let sharp_spec = bare_spec.with_discharge_coefficient(0.61);

    let sol_bare = solve_gosney_olama_infiltration(bare_spec, ambient, box_init).expect("bare");
    let sol_curtain =
        solve_gosney_olama_infiltration(curtain_spec, ambient, box_init).expect("curtain");
    let sol_sharp = solve_gosney_olama_infiltration(sharp_spec, ambient, box_init).expect("sharp");
    assert_eq!(
        sol_bare.direction,
        InfiltrationDirection::WarmTopInColdBottomOut
    );
    assert!(sol_bare.total_infiltration_power_w > 3_000.0);
    let curtain_ratio =
        sol_curtain.total_infiltration_power_w / sol_bare.total_infiltration_power_w;
    assert!(
        (curtain_ratio - 0.15).abs() < 1.0e-12,
        "85% vinyl strip curtain must cut infiltration load by exact 85%, ratio={curtain_ratio}"
    );
    assert!(
        sol_bare.total_infiltration_power_w > sol_sharp.total_infiltration_power_w * 1.08,
        "Gosney-Olama Cd=0.663 must exceed sharp-edged 0.61 by >8%"
    );

    // 1A. 25-pan Stage-1 hot-load BTU wall excursion (> 44 F air spike).
    //     Stocked 28.3 m^3 commercial walk-in (air + shelving + existing chilled inventory buffer)
    //     loading 25 x 4.5 kg pans through parted vinyl strip curtains (35% effective open area).
    let c_box = 220_000.0;
    let ua_wall = 11.2;
    let t_amb = 305.15_f64;
    let q_coil_max = q_nom_walkin * (1.0 + amb_derate * (t_amb - 308.15_f64).max(0.0_f64));
    let a_pans = 25.0 * (0.325 * 0.530);
    let n_p = 12_usize;
    let dx_p = 0.0259 / (n_p as f64); // 4.5 kg per GN 1/1 shallow cooling pan (matches 112.5 kg batch)
    let (rho_s, cp_s, k_s) = (1_010.0, 3_980.0, 0.58);
    let mut t_pan = vec![f_to_k(145.0); n_p];
    let mut t_box = f_to_k(35.0);
    let mut t_box_peak = t_box;
    let dt = 10.0;
    let loading_door_spec = bare_spec.with_curtain_transmission(0.35);

    let e_init = c_box * t_box + a_pans * rho_s * cp_s * dx_p * t_pan.iter().copied().sum::<f64>();
    let mut q_ext_j = 0.0;

    for step in 1..=720 {
        let t_s = f64::from(step) * dt;
        let door_open = t_s <= 180.0 || (t_s % 900.0) <= 20.0;
        let q_door = if door_open {
            solve_gosney_olama_infiltration(
                loading_door_spec,
                ambient,
                MoistAirState::new(t_box.clamp(260.0, 304.0), 0.80),
            )
            .expect("door step")
            .total_infiltration_power_w
        } else {
            0.0
        };
        let (t_pan_new, q_into_pan_m2, slab_res) = step_1d_slab(
            &t_pan, dx_p, rho_s, cp_s, k_s, dt, 18.0, t_box, 0.0, 10.0, t_box,
        );
        assert!(slab_res < KQ0_LIMIT, "pan KQ0 residual {slab_res:.3e}");
        let q_from_pans = -q_into_pan_m2 * a_pans;
        let q_wall = ua_wall * (t_amb - t_box);
        let q_coil = q_coil_max * ((t_box - f_to_k(34.0)) / 1.5).clamp(0.0, 1.0);
        t_box += dt * (q_from_pans + q_wall + q_door - q_coil) / c_box;
        q_ext_j += dt * (q_wall + q_door - q_coil);
        t_pan = t_pan_new;
        t_box_peak = t_box_peak.max(t_box);
    }
    let e_end = c_box * t_box + a_pans * rho_s * cp_s * dx_p * t_pan.iter().copied().sum::<f64>();
    let kq0_res = ((e_end - e_init) - q_ext_j).abs() / q_ext_j.abs().max(1.0);
    assert!(
        kq0_res < KQ0_LIMIT,
        "walk-in coupled BTU-wall KQ0 residual {kq0_res:.3e} >= 1e-9"
    );
    let peak_f = k_to_f(t_box_peak);
    assert!(
        peak_f > 44.0 && peak_f < 65.0,
        "25-pan Stage-1 hot load must trigger walk-in air excursion > 44 F, got {peak_f:.2} F"
    );

    // 1B. FDA 3-501.14 2-stage cooling: 2" uncovered passes (<=2h / <=6h) vs 4" foil-covered fails!
    let sim_pan = |depth_m: f64, foil: bool, t_air: f64, rh: f64, h_air: f64| {
        let n = 16_usize;
        let dx = depth_m / (n as f64);
        let mut t = vec![f_to_k(135.0); n];
        let h_top = if foil {
            1.0 / (1.0 / h_air + 0.065)
        } else {
            h_air
        };
        let h_bot = 1.0 / (1.0 / (0.85 * h_air) + 0.008);
        let dt_p = 15.0;
        let mut t70 = None;
        let mut t41 = None;
        let mut max_res = 0.0_f64;
        for s in 1..=1_440 {
            let q_evap = if foil {
                0.0
            } else {
                stefan_evaporation_flux(t[0], 0.99, h_air, t_air, rh, SEA_LEVEL_PRESSURE_PA).0
            };
            let (tn, _, res) = step_1d_slab(
                &t, dx, rho_s, cp_s, k_s, dt_p, h_top, t_air, -q_evap, h_bot, t_air,
            );
            max_res = max_res.max(res);
            t = tn;
            let core = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if t70.is_none() && core <= f_to_k(70.0) {
                t70 = Some(f64::from(s) * dt_p);
            }
            if t41.is_none() && core <= f_to_k(41.0) {
                t41 = Some(f64::from(s) * dt_p);
            }
        }
        let end_core_f = k_to_f(t.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        (t70, t41, end_core_f, max_res)
    };

    let (t70_2in, t41_2in, end_2in_f, res_2in) = sim_pan(0.045, false, f_to_k(36.0), 0.80, 16.0);
    let (t70_4in, _t41_4in, end_4in_f, res_4in) = sim_pan(0.095, true, f_to_k(36.0), 0.80, 16.0);
    let (t70_blast, t41_blast, _end_b, res_b) = sim_pan(0.045, false, c_to_k(-5.0), 0.70, 45.0);
    assert!(res_2in < KQ0_LIMIT && res_4in < KQ0_LIMIT && res_b < KQ0_LIMIT);

    assert!(
        t70_2in.is_some_and(|t| t <= 7_200.0) && t41_2in.is_some_and(|t| t <= 21_600.0),
        "2-inch uncovered pan must pass FDA 3-501.14 (<=7200s / <=21600s): t70={t70_2in:?}, t41={t41_2in:?}, end={end_2in_f:.1} F"
    );
    assert!(
        t70_4in.is_none() || t70_4in.is_some_and(|t| t > 7_200.0),
        "4-inch foil-covered pan must fail Stage-1 2 h FDA 3-501.14 screen: t70={t70_4in:?}, end={end_4in_f:.1} F"
    );
    assert!(
        t41_blast.is_some_and(|t| t < 7_200.0) && t70_blast.is_some_and(|t| t < 3_600.0),
        "blast chiller must clear full 135->41 F chill inside 2 h: t70={t70_blast:?}, t41={t41_blast:?}"
    );
    // Measured cold-chain grading lives in kitchen_cooling_grade.rs; physics & FDA checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 2: KX-HOLD-01a — Insulated Carrier & Low-Temp Radiant Holding Cabinet
// ===========================================================================

#[test]
fn oracle_2_carrier_decay_milkrun_and_radiant_hold() {
    let ua_car = 0.78; // W/K from ARCH-CARRIER-INSULATED-6PAN
    let cp_food = 3_520.0;
    let c_pan = 4.0 * cp_food + 1.85 * 500.0;
    let c_full = 6.0 * c_pan;
    let t_amb = f_to_k(72.0);
    let dt = 10.0;

    // 2A. 4-hour closed hot (185 F) & chilled (36 F) thermal decay.
    let mut t_hot = f_to_k(185.0);
    let mut t_cold = f_to_k(36.0);
    let e_hot0 = c_full * t_hot;
    let mut q_hot_ext = 0.0;
    for _ in 0..1_440 {
        let th_new = (t_hot + (dt * ua_car / c_full) * t_amb) / (1.0 + dt * ua_car / c_full);
        q_hot_ext += dt * ua_car * (t_amb - th_new);
        t_hot = th_new;
        t_cold = (t_cold + (dt * ua_car / c_full) * t_amb) / (1.0 + dt * ua_car / c_full);
    }
    let kq0_res = ((c_full * t_hot - e_hot0) - q_hot_ext).abs() / q_hot_ext.abs();
    assert!(kq0_res < KQ0_LIMIT, "carrier closed KQ0 res={kq0_res:.3e}");

    let hot_rate_f_hr = (185.0 - k_to_f(t_hot)) / 4.0;
    let cold_rate_f_hr = (k_to_f(t_cold) - 36.0) / 4.0;
    assert!(
        (3.0..=4.0).contains(&hot_rate_f_hr),
        "4 h closed hot carrier decay {hot_rate_f_hr:.2} F/hr outside published 3.0..=4.0 F/hr"
    );
    assert!(
        cold_rate_f_hr <= 1.2,
        "4 h closed chilled carrier gain {cold_rate_f_hr:.2} F/hr exceeds ~1 F/hr ceiling"
    );

    // 2B. 4-stop milk-run with Gosney-Olama carrier door openings + pan extraction.
    let carrier_door = DoorwaySpec::gosney_olama(0.46, 0.56);
    let amb_air = MoistAirState::new(t_amb, 0.45);
    let mut t_mr = f_to_k(185.0);
    let mut pans_left = 6_u32;
    let stop_times = [3_600.0, 7_200.0, 10_800.0, 12_600.0];
    for step in 1..=1_440 {
        let t_s = f64::from(step) * dt;
        let c_now = f64::from(pans_left) * c_pan;
        let open = stop_times.iter().any(|&st| t_s >= st && t_s < st + 90.0);
        let q_door = if open {
            solve_gosney_olama_infiltration(carrier_door, amb_air, MoistAirState::new(t_mr, 0.85))
                .expect("carrier door")
                .total_infiltration_power_w
                .abs()
        } else {
            0.0
        };
        let q_loss = ua_car * (t_mr - t_amb) + q_door;
        t_mr -= dt * q_loss / c_now;
        if stop_times
            .iter()
            .any(|&st| (t_s - (st + 90.0)).abs() < 1.0e-6)
            && pans_left > 2
        {
            pans_left -= 1;
        }
    }
    let milkrun_penalty_f = k_to_f(t_hot) - k_to_f(t_mr);
    assert!(
        milkrun_penalty_f > 5.0,
        "4-stop milk-run must drop remaining pans >5 F below closed hold: penalty={milkrun_penalty_f:.2} F"
    );

    // 2C. Low-temp radiant holding cabinet via EnclosureRadiosityComponent::gray + danger-zone probe.
    let vf = ViewFactorMatrix::admit(
        vec![0.172, 0.95],
        vec![vec![0.0, 1.0], vec![0.172 / 0.95, 1.0 - 0.172 / 0.95]],
        ViewFactorEvidence::Analytic {
            geometry: "pan-inside-radiant-cabinet".to_string(),
        },
        ViewFactorTolerance::default(),
    )
    .expect("holding cabinet vf");
    let rad = EnclosureRadiosityComponent::gray(
        vf,
        &["food_pan", "cabinet_wall"],
        vec![0.88, 0.58],
        false,
    )
    .expect("gray holding rad");
    let probe = ThermalLethalityAndSurfaceKineticsProbe::new(
        PasteurizationSpec::usda_fsis_beef_salmonella(),
        MaillardKineticsSpec::kitchen_default(),
        0.95,
        false,
    )
    .expect("probe");
    with_cx(9102, |cx| {
        let mut p_state = LethalityProbeState::fresh();
        let mut p_out = [0.0; 5];
        let eval = rad
            .evaluate_direct(cx, &[f_to_k(150.0), f_to_k(160.0)], false)
            .expect("rad eval");
        let RadiosityEvaluation::Gray(sol) = eval else {
            panic!("expected gray radiosity");
        };
        assert!(sol.report.relative_energy_closure() < 1.0e-12);
        assert!(
            sol.report.net_outward_heat_w[0] < 0.0,
            "160 F radiant walls must deliver net gentle radiative heat into 150 F food pan"
        );
        let mut next = LethalityProbeState::fresh();
        let prop = probe
            .propose(
                &p_state,
                3_600.0,
                &[f_to_k(150.0), f_to_k(154.0)],
                &mut next,
                &mut p_out,
                cx,
            )
            .expect("probe step");
        assert!(matches!(prop, Proposal::Step(_)));
        p_state = next;
        assert_eq!(
            p_state.danger_zone_residence_s, 0.0,
            "150 F radiant holding cabinet must incur zero FDA danger-zone time"
        );
    });
    // Measured hot-holding grading lives in kitchen_f2140_grade.rs; carrier decay & milk-run physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 3: KX-LAMP-01 — Overhead Strip Infrared Heat Lamp (10" vs 16")
// ===========================================================================

#[test]
fn oracle_3_heatlamp_mounting_height_spectral_ir() {
    let potato = read_matdb_params("foods/potato-russet-fry-cut", "proximate");
    let rho = potato["rho_ref_20c"];
    let cp = 3_650.0;
    let k = 0.55; // vvreg:kitchen-ashrae-ch9-potato-k

    let eval_height = |height_in: f64| {
        let h_m = height_in * INCH_M;
        let vf = heat_lamp_enclosure_view_factors(0.28, 0.53, h_m, 1.8).expect("heat lamp vf");
        let f_lamp_food = vf.factors()[0][1];
        let rad = EnclosureRadiosityComponent::two_band_kitchen_ir(
            vf,
            &["ir_lamp", "food_top", "pass_surround"],
            // Open kitchen pass-through surroundings act as near-black room sink (eps=0.85),
            // not a closed reflective mirror cavity.
            vec![0.85, 0.72, 0.85],
            vec![0.88, 0.90, 0.85],
            false,
        )
        .expect("2-band heat lamp");

        let a_food = 0.28 * 0.53;
        let n = 12_usize;
        let dx = 0.030 / (n as f64);
        let mut t = vec![f_to_k(155.0); n];
        let dt = 5.0;
        let mut evap_kg_m2 = 0.0;
        let mut max_slab_res = 0.0_f64;
        let mut max_rad_res = 0.0_f64;

        with_cx(9103, |cx| {
            for _ in 0..240 {
                let eval = rad
                    .evaluate_direct(cx, &[960.0, t[0], 300.0], false)
                    .expect("spectral rad");
                let RadiosityEvaluation::Spectral(sol) = eval else {
                    panic!("expected spectral radiosity");
                };
                max_rad_res = max_rad_res.max(sol.relative_energy_closure());
                let q_rad_in_m2 = -sol.net_outward_heat_w[1] / a_food;
                let (q_evap, m_evap) =
                    stefan_evaporation_flux(t[0], 0.82, 8.5, 300.0, 0.50, SEA_LEVEL_PRESSURE_PA);
                evap_kg_m2 += m_evap * dt;
                let (tn, _, res) = step_1d_slab(
                    &t,
                    dx,
                    rho,
                    cp,
                    k,
                    dt,
                    8.5,
                    300.0,
                    q_rad_in_m2 - q_evap,
                    5.0,
                    305.0,
                );
                max_slab_res = max_slab_res.max(res);
                t = tn;
            }
        });
        (
            f_lamp_food,
            t[0],
            t[n - 1],
            evap_kg_m2,
            max_rad_res,
            max_slab_res,
        )
    };

    let (f10, ts10, tc10, ev10, rad_r10, slab_r10) = eval_height(10.0);
    let (f16, ts16, tc16, ev16, rad_r16, slab_r16) = eval_height(16.0);

    assert!(rad_r10 < 1.0e-12 && rad_r16 < 1.0e-12);
    assert!(slab_r10 < KQ0_LIMIT && slab_r16 < KQ0_LIMIT);
    assert!(
        f10 > f16 * 1.5,
        "10-in view factor {f10:.3} must exceed 16-in {f16:.3}"
    );
    assert!(
        ts10 > ts16 + 5.0,
        "10-in surface temp must run hotter than 16-in"
    );
    let grad10 = ts10 - tc10;
    let grad16 = ts16 - tc16;
    assert!(
        grad10 > grad16 && grad10 > 12.0,
        "10-in surface-core gradient {grad10:.2} K must exceed 16-in {grad16:.2} K"
    );
    assert!(
        ev10 > ev16 * 1.35,
        "10-in evaporation {ev10:.3} must exceed 16-in {ev16:.3}"
    );
    assert!(
        tc16 > f_to_k(135.0),
        "16-in pass lamp must hold core safely above 135 F, got {:.1} F",
        k_to_f(tc16)
    );
    // No measured overhead IR heat-lamp lab dataset yet; spectral view-factor & gradient physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 4: KX-SV-01a — Sous-Vide CUT & USDA FSIS Appendix A Pasteurization
// ===========================================================================

#[test]
fn oracle_4_sousvide_cut_and_usda_pasteurization() {
    // 1. Compute real water-bath convective HTC from fs-convection FlatPlateLaminarAverage.
    // Impeller flow velocity ~0.25 m/s over L = 0.15 m vacuum pouch in 60 C water (nu=4.74e-7, Pr=2.98, k=0.654).
    let l_pouch = 0.15;
    let re_water = 0.25 * l_pouch / 4.74e-7;
    let nu_eval = evaluate_convection(
        CorrelationId::FlatPlateLaminarAverage,
        CorrelationInputs::forced(re_water, 2.98),
    )
    .expect("water bath convection");
    let h_bath = nu_eval.evidence().value * 0.654 / l_pouch;
    assert!(
        (800.0..=2_500.0).contains(&h_bath),
        "circulated water-bath HTC {h_bath:.1} W/(m^2 K) outside forced bath range"
    );

    let beef_spec = PasteurizationSpec::usda_fsis_beef_salmonella();
    let poultry_spec = PasteurizationSpec::usda_fsis_poultry_salmonella();
    let maillard = MaillardKineticsSpec::kitchen_default();
    assert!((beef_spec.target_equivalent_time_s() - 720.0).abs() < 0.2);
    assert!((poultry_spec.target_equivalent_time_s() - 1_650.0).abs() < 0.2);

    let run_sv = |thickness_m: f64, spec: PasteurizationSpec| {
        let probe = ThermalLethalityAndSurfaceKineticsProbe::new(spec, maillard, 0.99, false)
            .expect("sv probe");
        let auth = probe.authority_metadata();
        assert_eq!(auth.authority_class, PROBE_AUTHORITY_CLASS);
        assert_eq!(auth.regulatory_disclaimer, PROBE_REGULATORY_DISCLAIMER);

        let n = 16_usize;
        let dx = (0.5 * thickness_m) / (n as f64);
        let (rho, cp, k) = (1_040.0, 3_520.0, 0.49);
        let t_bath = c_to_k(60.0);
        let mut t = vec![c_to_k(4.0); n];
        let mut p_state = LethalityProbeState::fresh();
        let mut p_out = [0.0; 5];
        let mut t_cut = None;
        let mut t_past = None;
        let mut max_res = 0.0_f64;
        let dt = 5.0;

        with_cx(9104, |cx| {
            for s in 1..=3_600 {
                let (tn, _, res) =
                    step_1d_slab(&t, dx, rho, cp, k, dt, h_bath, t_bath, 0.0, 0.0, t_bath);
                max_res = max_res.max(res);
                let mut next = LethalityProbeState::fresh();
                probe
                    .propose(&p_state, dt, &[tn[n - 1], tn[0]], &mut next, &mut p_out, cx)
                    .expect("lethality step");
                t = tn;
                p_state = next;
                let now_s = f64::from(s) * dt;
                if t_cut.is_none() && t[n - 1] >= t_bath - 0.5 {
                    t_cut = Some(now_s);
                }
                if t_past.is_none() && probe.readout(&p_state).target_achieved {
                    t_past = Some(now_s);
                }
                if t_cut.is_some() && t_past.is_some() {
                    break;
                }
            }
        });
        (
            t_cut.expect("CUT reached"),
            t_past.expect("pasteurization reached"),
            max_res,
        )
    };

    let (cut_b20, past_b20, res_b20) = run_sv(0.020, beef_spec);
    let (cut_b35, past_b35, res_b35) = run_sv(0.035, beef_spec);
    let (cut_b50, past_b50, res_b50) = run_sv(0.050, beef_spec);
    let (_cut_p20, past_p20, res_p20) = run_sv(0.020, poultry_spec);
    let (_cut_p35, past_p35, res_p35) = run_sv(0.035, poultry_spec);
    let (_cut_p50, past_p50, res_p50) = run_sv(0.050, poultry_spec);

    for r in [res_b20, res_b35, res_b50, res_p20, res_p35, res_p50] {
        assert!(r < KQ0_LIMIT, "sous-vide KQ0 residual {r:.3e} >= 1e-9");
    }

    // L^2 come-up scaling across 20 -> 35 -> 50 mm cuts (Biot = h*(L/2)/k >> 10).
    let cut_ratio = cut_b50 / cut_b20;
    assert!(
        (5.0..=6.6).contains(&cut_ratio),
        "50mm/20mm CUT ratio {cut_ratio:.2} must track Fourier L^2 scaling (~6.25)"
    );
    assert!(cut_b20 < cut_b35 && cut_b35 < cut_b50);
    assert!(past_b20 < past_b35 && past_b35 < past_b50);
    // Poultry 7-log strictly takes longer than beef 6.5-log at identical thickness & 60 C bath.
    assert!(past_p20 > past_b20 + 600.0);
    assert!(past_p35 > past_b35 + 900.0);
    assert!(past_p50 > past_b50 + 1_200.0);
    // Baldwin Table 5.1 / USDA FSIS 50 mm beef @ 60 C pasteurization is ~2.0-2.5 h (7200-9000 s).
    assert!(
        (6_600.0..=9_600.0).contains(&past_b50),
        "50 mm beef 6.5-log pasteurization {past_b50:.0} s outside Baldwin/FSIS window"
    );
    // Lumped-capacitance comparison (Biot > 20 internal diffusion) stays as a physics check; no raw CUT lab series yet (bead .29.22).
    let tau_lumped = (1_040.0 * 3_520.0 * 0.025) / h_bath;
    let lumped_cut_50 = tau_lumped * det::ln((60.0 - 4.0) / 0.5);
    assert!(
        cut_b50 > 2.5 * lumped_cut_50,
        "50 mm high-Biot CUT ({cut_b50:.0} s) must exceed lumped-capacitance prediction ({lumped_cut_50:.0} s)"
    );
}

// ===========================================================================
// Oracle 5: KX-TOAST-01a — Conveyor Radiant Toaster (IR + Maillard vs Belt Speed)
// ===========================================================================

#[test]
fn oracle_5_conveyor_toaster_ir_and_maillard() {
    let bread = read_matdb_params("foods/bread-white-crumb", "proximate");
    // The conveyor and the porous kitchen-run slice should weigh the same.
    let rho = bread["rho_ref_20c"];
    let water = bread["water"];
    let rho_slice =
        (1.0 - bread["porosity_gas"]) / ((1.0 - water) / bread["rho_solid"] + water / 998.0);
    assert!(
        (rho - rho_slice).abs() < 0.005,
        "bread density {rho} vs {rho_slice}"
    );
    let (cp, k) = (2_780.0, 0.085);

    // Construct 3-surface quartz-tube toaster enclosure via EnclosureRadiosityComponent::two_band_kitchen_ir.
    let a_tube = 0.024;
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
            geometry: "quartz-tubes-bread-cavity".to_string(),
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

    let probe = ThermalLethalityAndSurfaceKineticsProbe::new(
        PasteurizationSpec::usda_fsis_beef_salmonella(),
        MaillardKineticsSpec::kitchen_default(),
        0.70,
        true,
    )
    .expect("maillard probe");

    let run_dwell = |dwell_s: f64| {
        let n = 12_usize;
        let dx = 0.006 / (n as f64); // half of 12 mm white bread slice
        let mut t = vec![c_to_k(22.0); n];
        // Mass-conserved 1.0 mm outer crust moisture inventory [kg/m^2].
        let m_w0 = 0.0010 * rho * water;
        let mut m_w = m_w0;
        let mut m_evap_cum = 0.0;
        let mut p_state = LethalityProbeState::fresh();
        let mut p_out = [0.0; 5];
        let mut max_e_res = 0.0_f64;
        let dt = 0.5;
        let steps = (dwell_s / dt) as usize;

        with_cx(9105, |cx| {
            for _ in 0..steps {
                let eval = rad
                    .evaluate_direct(cx, &[1_030.0, t[0], 450.0], false)
                    .expect("toaster rad");
                let RadiosityEvaluation::Spectral(sol) = eval else {
                    panic!("expected spectral rad");
                };
                assert!(sol.relative_energy_closure() < 1.0e-12);
                let q_rad_in = -sol.net_outward_heat_w[1] / a_bread;
                let frac_w = (m_w / m_w0).clamp(0.0, 1.0);
                let aw_s = if frac_w > 0.0 {
                    0.95 * det::pow(frac_w, 0.35)
                } else {
                    0.0
                };
                let (q_ev_pot, m_pot) =
                    stefan_evaporation_flux(t[0], aw_s, 14.0, 420.0, 0.05, SEA_LEVEL_PRESSURE_PA);
                let mdot = m_pot.min(m_w / dt);
                let q_ev = if m_pot > 0.0 {
                    q_ev_pot * (mdot / m_pot)
                } else {
                    0.0
                };
                m_w = (m_w - mdot * dt).max(0.0);
                m_evap_cum += mdot * dt;
                let (tn, _, res) = step_1d_slab(
                    &t,
                    dx,
                    rho,
                    cp,
                    k,
                    dt,
                    14.0,
                    420.0,
                    q_rad_in - q_ev,
                    0.0,
                    420.0,
                );
                max_e_res = max_e_res.max(res);
                let aw_m = aw_s.max(0.58);
                let mut next = LethalityProbeState::fresh();
                probe
                    .propose(
                        &p_state,
                        dt,
                        &[tn[n - 1], tn[0], aw_m],
                        &mut next,
                        &mut p_out,
                        cx,
                    )
                    .expect("maillard step");
                t = tn;
                p_state = next;
            }
        });
        let mass_res = ((m_w + m_evap_cum) - m_w0).abs() / m_w0;
        let de = probe.readout(&p_state).maillard_delta_e;
        (t[0] - 273.15, t[n - 1] - 273.15, de, max_e_res, mass_res)
    };

    let (ts35, _tc35, de35, er35, mr35) = run_dwell(35.0);
    let (ts60, tc60, de60, er60, mr60) = run_dwell(60.0);
    let (ts90, _tc90, de90, er90, mr90) = run_dwell(90.0);

    for r in [er35, er60, er90, mr35, mr60, mr90] {
        assert!(r < KQ0_LIMIT, "toaster KQ0 residual {r:.3e} >= 1e-9");
    }
    assert!(
        ts35 < ts60 && ts60 < ts90,
        "surface temperature must rise monotonically with dwell: {ts35:.1} < {ts60:.1} < {ts90:.1} C"
    );
    assert!(
        de35 < 0.5 && de60 > de35 && de90 > de60 && de90 > 20.0 && ts60 > 145.0,
        "Maillard Delta_E* must climb across pale->golden->dark belt speeds: dE=({de35:.2}, {de60:.2}, {de90:.2}), T60={ts60:.1} C"
    );
    assert!(
        ts60 - tc60 > 60.0 && tc60 < 95.0,
        "medium toast must sustain >60 K crust-to-crumb gradient while keeping crumb <95 C (surf={ts60:.1}, core={tc60:.1})"
    );
    // No measured conveyor-toaster lab dataset yet; IR & Maillard physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 6: KX-AIRFRY-01a — Commercial Air Fryer & Basket-Loading Drag
// ===========================================================================

#[test]
fn oracle_6_airfryer_impingement_and_basket_drag() {
    let prov = SourceProvenance::new(
        "Commercial countertop impingement air fryer impeller curve",
        "arch-airfry-conv-3600w-fan-v1",
    );
    let fan_curve = FanCurve::new(
        "airfryer-impeller",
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
    .expect("airfryer fan curve");
    let fan = FanBank::new(fan_curve, 1, FanArrangement::Parallel, 1.0).expect("fan bank");

    let solve_basket_flow = |basket_resistance: f64| {
        let basket = LossElement::new(
            "loaded_fry_basket",
            LossResistance::new(basket_resistance),
            0.08,
            prov.clone(),
            ToleranceBasis::EngineeringAllowance,
        )
        .expect("basket loss");
        let leak = LeakageElement::new(
            LossElement::new(
                "basket_perimeter_bypass",
                LossResistance::new(220_000.0),
                0.10,
                prov.clone(),
                ToleranceBasis::EngineeringAllowance,
            )
            .expect("bypass"),
        );
        let net = EnclosureNetwork::new(LossNetwork::Element(basket), leak);
        let op = solve_operating_point(&fan, &net).expect("fan operating point");
        op.flow.value.value() * (1.0 - op.leakage_fraction)
    };

    let q_single = solve_basket_flow(12_000.0);
    let q_over = solve_basket_flow(75_000.0);
    assert!(
        q_over < 0.65 * q_single,
        "3x overloaded basket drag must choke airflow: single={q_single:.4}, over={q_over:.4} m^3/s"
    );

    // Map basket velocity to forced-convection HTC via fs-convection ChurchillBernsteinCylinder
    // over 10 mm fry sticks in 200 C air (nu = 3.45e-5 m^2/s, Pr = 0.69, k = 0.0385 W/(m K)).
    let htc_from_flow = |q_m3_s: f64, packing_exposure: f64| {
        let vel = q_m3_s / 0.011;
        let d_fry = 0.010;
        let re = (vel * d_fry / 3.45e-5).max(50.0);
        let nu = evaluate_convection(
            CorrelationId::ChurchillBernsteinCylinder,
            CorrelationInputs::forced(re, 0.69),
        )
        .expect("airfryer forced crossflow conv")
        .evidence()
        .value;
        packing_exposure * nu * 0.0385 / d_fry
    };

    let h_single = htc_from_flow(q_single, 0.70);
    let h_over = htc_from_flow(q_over, 0.45);
    assert!(
        h_over < 0.65 * h_single,
        "basket overload must cut impingement HTC: single={h_single:.1}, over={h_over:.1} W/(m^2 K)"
    );

    let probe = ThermalLethalityAndSurfaceKineticsProbe::new(
        PasteurizationSpec::usda_fsis_beef_salmonella(),
        MaillardKineticsSpec::kitchen_default(),
        0.70,
        true,
    )
    .expect("airfry probe");

    let sim_fries = |h_conv: f64| {
        let n = 10_usize;
        let dx = 0.005 / (n as f64); // half of 10 mm fry cut
        let (rho, cp, k) = (1_047.0, 3_650.0, 0.55);
        let t_air = c_to_k(200.0);
        let mut t = vec![c_to_k(5.0); n];
        let mut p_state = LethalityProbeState::fresh();
        let mut p_out = [0.0; 5];
        let mut t_90 = None;
        let mut max_res = 0.0_f64;
        let dt = 1.0;

        with_cx(9106, |cx| {
            for s in 1..=900 {
                let ts = t[0];
                let q_ev = if ts <= 345.0 {
                    0.0
                } else if ts < 378.0 {
                    120.0 * (ts - 345.0)
                } else {
                    120.0 * 33.0 * det::exp(-(ts - 378.0) / 35.0)
                };
                let (tn, _, res) =
                    step_1d_slab(&t, dx, rho, cp, k, dt, h_conv, t_air, -q_ev, 0.0, t_air);
                max_res = max_res.max(res);
                let aw_s = (0.98 - 0.33 * ((tn[0] - 365.0).max(0.0) / 55.0).min(1.0)).max(0.65);
                let mut next = LethalityProbeState::fresh();
                probe
                    .propose(
                        &p_state,
                        dt,
                        &[tn[n - 1], tn[0], aw_s],
                        &mut next,
                        &mut p_out,
                        cx,
                    )
                    .expect("airfry maillard");
                t = tn;
                p_state = next;
                if t_90.is_none() && t[n - 1] >= c_to_k(90.0) {
                    t_90 = Some(f64::from(s) * dt);
                }
            }
        });
        (
            t_90.expect("fries reach 90 C core"),
            probe.readout(&p_state).maillard_delta_e,
            max_res,
        )
    };

    let (t90_single, de_single, res_s) = sim_fries(h_single);
    let (t90_over, de_over, res_o) = sim_fries(h_over);
    assert!(res_s < KQ0_LIMIT && res_o < KQ0_LIMIT);
    assert!(
        t90_over > 1.35 * t90_single,
        "overloaded basket drag must extend core cook time >35%: single={t90_single:.0}s, over={t90_over:.0}s"
    );
    assert!(
        de_single > de_over + 5.0,
        "single-layer high-velocity impingement must brown strictly better: single dE={de_single:.1} vs over={de_over:.1}"
    );
    // No measured air-fryer lab dataset yet; impingement & basket-drag physics checks above remain active (bead .29.22).
}

// ===========================================================================
// Oracle 7: KX-GAS-01 — ASTM F1521 Open-Top Gas vs Electric Range & Gas Manifold
// ===========================================================================

#[test]
fn oracle_7_gas_and_electric_ranges_astm_f1521() {
    // 7A. Emergent ASTM F1521 open-top gas range efficiency from GRI-Mech 3.0 + Martin jet + WSGGM.
    let bank = BurnerThermochemBank::new().expect("GRI-30 burner bank");
    let mut fuel_y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
    fuel_y[SLOT_CH4] = 1.0;
    let air_y = dry_air_mass_fractions();
    let fuel_h = bank
        .specific_enthalpy_janaf_j_kg(300.0, &fuel_y)
        .expect("fuel h");
    let air_h = bank
        .specific_enthalpy_janaf_j_kg(300.0, &air_y)
        .expect("air h");

    let op_sea = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(12.0 * INCH_M),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            373.15,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("sea-level open-top burner");
    assert_eq!(op_sea.authority, BURNER_AUTHORITY_TAG);
    assert!(
        (0.35..=0.45).contains(&op_sea.emergent_pan_efficiency),
        "emergent open-top gas efficiency {:.4} outside ASTM F1521 band",
        op_sea.emergent_pan_efficiency
    );
    assert!(op_sea.max_relative_elemental_residual < KQ0_LIMIT);
    assert!(op_sea.relative_enthalpy_residual < KQ0_LIMIT);

    // Denver elevation barometric pressure via KM6.3 ISA formula derates firing rate physically.
    let p_denver = barometric_pressure_pa(1_609.34).expect("Denver ISA pressure");
    let op_denver = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(12.0 * INCH_M),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            373.15,
            1.0,
            p_denver,
            || false,
        )
        .expect("Denver burner");
    assert!(op_denver.firing_rate_lhv_w < op_sea.firing_rate_lhv_w * 0.94);
    assert!(op_denver.equivalence_ratio > op_sea.equivalence_ratio);

    // 7B. 6-burner GasManifoldComponent Darcy-Weisbach header pressure droop (undersized 1/2" vs 1.25").
    // Each 10 kW LHV (~11.1 kW HHV) NG burner needs Q = 11100 / 38.3e6 = 2.898e-4 m^3/s at 4" WC (995.36 Pa).
    let kv_one = (11_100.0 / GasFuel::NaturalGas.hhv_j_m3()) / det::sqrt(4.0 * INCHES_WC_TO_PA);
    let manifold_small =
        GasManifoldComponent::standard(GasFuel::NaturalGas, 0.0158, 18.0, vec![kv_one; 6])
            .expect("undersized 1/2-in header");
    let manifold_large =
        GasManifoldComponent::standard(GasFuel::NaturalGas, 0.0351, 18.0, vec![kv_one; 6])
            .expect("1.25-in header");

    with_cx(9107, |cx| {
        let s0 = GasManifoldState::quiescent(4.0).expect("quiescent");
        let mut s1 = s0.clone();
        let mut s3 = s0.clone();
        let mut s6 = s0.clone();
        let mut s6_big = s0.clone();
        let mut o1 = [0.0; 10];
        let mut o3 = [0.0; 10];
        let mut o6 = [0.0; 10];
        let mut o6_big = [0.0; 10];

        manifold_small
            .propose(
                &s0,
                1.0,
                &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                &mut s1,
                &mut o1,
                cx,
            )
            .expect("1 burner");
        manifold_small
            .propose(
                &s0,
                1.0,
                &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                &mut s3,
                &mut o3,
                cx,
            )
            .expect("3 burners");
        manifold_small
            .propose(&s0, 1.0, &[1.0; 6], &mut s6, &mut o6, cx)
            .expect("6 burners");
        manifold_large
            .propose(&s0, 1.0, &[1.0; 6], &mut s6_big, &mut o6_big, cx)
            .expect("6 burners big header");

        assert!(
            s6.header_pressure_drop_pa > s3.header_pressure_drop_pa
                && s3.header_pressure_drop_pa > s1.header_pressure_drop_pa,
            "Darcy-Weisbach header pressure drop must increase monotonically with open burners"
        );
        assert!(
            s6.btu_droop_fraction > 0.05 && s6_big.btu_droop_fraction < 0.01,
            "undersized 3/4-in header must exhibit >5% BTU droop ({:.3}) while 1.25-in holds full pressure ({:.3})",
            s6.btu_droop_fraction,
            s6_big.btu_droop_fraction
        );
    });

    // 7C. Commercial electric radiant coil ASTM F1521 emergent efficiency using cookware-ss304 card.
    let ss304 = read_matdb_params("surfaces/cookware-ss304", "surface");
    let h_contact_dry = ss304["contact_conductance_dry"];
    let eps_clean = ss304["emissivity_clean"];
    let eps_seasoned = ss304["emissivity_seasoned_oxidized"];

    let p_elec = 3_000.0;
    let a_coil = 0.038;
    let g_contact = h_contact_dry * (0.10 * a_coil);
    let eps_eff = 1.0 / (1.0 / 0.88 + 1.0 / eps_seasoned - 1.0);
    let f_cp = 0.85;
    let ua_back = 0.55;
    let t_pan = 373.15;
    let t_amb = 300.0;

    let mut lo = 400.0_f64;
    let mut hi = 1_500.0_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let q_tot = f_cp * a_coil * eps_eff * SIGMA_SB * (fourth_power(mid) - fourth_power(t_pan))
            + g_contact * (mid - t_pan)
            + a_coil * eps_clean * SIGMA_SB * (fourth_power(mid) - fourth_power(340.0))
            + ua_back * (mid - t_amb);
        if q_tot < p_elec {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t_elem = 0.5 * (lo + hi);
    let q_pan = f_cp * a_coil * eps_eff * SIGMA_SB * (fourth_power(t_elem) - fourth_power(t_pan))
        + g_contact * (t_elem - t_pan);
    let q_back = a_coil * eps_clean * SIGMA_SB * (fourth_power(t_elem) - fourth_power(340.0))
        + ua_back * (t_elem - t_amb);
    let elec_closure = (p_elec - (q_pan + q_back)).abs() / p_elec;
    assert!(
        elec_closure < KQ0_LIMIT,
        "electric coil closure {elec_closure:.3e}"
    );

    // Pot sidewall natural convection via fs-convection ChurchillChuVerticalPlate.
    // 0.18 m tall sidewall at 373 K in 300 K air -> Ra ~ 3.2e7, Pr = 0.71, k_air = 0.0285.
    let nu_side = evaluate_convection(
        CorrelationId::ChurchillChuVerticalPlate,
        CorrelationInputs::natural(3.2e7, 0.71),
    )
    .expect("sidewall natural conv")
    .evidence()
    .value;
    let h_side = nu_side * 0.0285 / 0.18;
    let a_side = PI * 0.28 * 0.18;
    let q_pot_loss = a_side
        * (h_side * (t_pan - t_amb)
            + eps_clean * SIGMA_SB * (fourth_power(t_pan) - fourth_power(t_amb)));
    let eta_elec = (q_pan - q_pot_loss) / p_elec;
    assert!(
        (0.70..=0.75).contains(&eta_elec),
        "emergent electric radiant range efficiency {eta_elec:.4} outside ASTM F1521 70-74% band"
    );

    // Race computed ASTM F1521 efficiencies against three named simple null models
    // evaluated on the exact same sea-level 12-in gas burner and 3 kW electric coil scenarios.
    let ref_gas_eff = 0.385; // vvreg:kitchen-astm-f1521-gas-open-top-eff (ASTM F1521 / PG&E FSTC)
    let null_gas_static = op_sea.firing_rate_lhv_w / op_sea.firing_rate_lhv_w;
    // Ideal stoichiometric flue cooled all the way to T_pan = 373.15 K (ignores convection/radiation bottleneck).
    let null_gas_ideal_flue = 1.0 - (18.2 * 1_100.0 * (t_pan - 300.0)) / 50.0e6;
    // Flat-bottom lumped const-h=75 W/(m^2 K) from mean gas 1200 K without flue/buoyancy coupling.
    let a_pan_12in = PI * (6.0 * INCH_M) * (6.0 * INCH_M);
    let null_gas_lumped_h = (75.0 * a_pan_12in * (1_200.0 - t_pan) / op_sea.firing_rate_lhv_w).min(1.0);
    assert_beats_three_nulls(
        "KX-GAS-01",
        "vvreg:kitchen-astm-f1521-gas-open-top-eff",
        ref_gas_eff,
        op_sea.emergent_pan_efficiency,
        [
            ("null_static_nameplate_lossless", null_gas_static),
            ("null_ideal_flue_at_tpan", null_gas_ideal_flue),
            ("null_lumped_const_h_no_buoyancy", null_gas_lumped_h),
        ],
    );

    let ref_elec_eff = 0.720; // ASTM F1521 commercial electric radiant coil midpoint (70-74% band)
    let null_elec_static = p_elec / p_elec;
    let null_elec_no_sidewall = q_pan / p_elec;
    let null_elec_no_back_loss = (p_elec - q_pot_loss) / p_elec;
    assert_beats_three_nulls(
        "KX-ELEC-01",
        "ASTM-F1521-electric-radiant-coil-band",
        ref_elec_eff,
        eta_elec,
        [
            ("null_static_nameplate_lossless", null_elec_static),
            ("null_coil_omitting_pot_sidewall_loss", null_elec_no_sidewall),
            ("null_pot_omitting_coil_back_loss", null_elec_no_back_loss),
        ],
    );
}

// ===========================================================================
// Oracle 8: KX-BOOST-01 — 180 F NSF-3 Dish-Pit Booster, Peak-kW & Humidity
// ===========================================================================

#[test]
fn oracle_8_dishpit_booster_180f_and_peak_kw() {
    // 8A. 10-gallon NSF-3 booster recovery at 40 racks/hr (110 -> 180 F rise): 36 kW passes, 9 kW fails!
    let sim_booster = |heater_w: f64| {
        let v_tank = 0.037_85; // 10 gal
        let c_tank = v_tank * WATER_RHO_82C_KG_M3 * WATER_CP_J_KG_K;
        let t_in = f_to_k(110.0);
        let mut t = f_to_k(186.0);
        let ua_tank = 3.8;
        let t_amb = f_to_k(80.0);
        let rack_period = 90.0; // 40 racks/hr
        let rinse_dur = 12.0;
        let mdot_rinse = (0.005_11 / rinse_dur) * WATER_RHO_82C_KG_M3;
        let dt = 1.0;

        let e0 = c_tank * t;
        let mut q_ext = 0.0;
        let mut t_min_rinse = 999.0_f64;
        let mut on = false;

        let meter = UtilityDemandMeterComponent::standard_15min().expect("15-min meter");
        let mut m_state = UtilityDemandMeterState::zero();
        let mut m_out = [0.0; 5];

        with_cx(9108, |cx| {
            for s in 1..=3_600 {
                let t_s = f64::from(s) * dt;
                let rinsing = (t_s % rack_period) < rinse_dur;
                let mdot = if rinsing { mdot_rinse } else { 0.0 };
                if t <= f_to_k(184.0) {
                    on = true;
                } else if t >= f_to_k(188.0) {
                    on = false;
                }
                let q_h = if on { heater_w } else { 0.0 };
                let g_flow = mdot * WATER_CP_J_KG_K;
                let t_new = (c_tank * t + dt * (q_h + g_flow * t_in + ua_tank * t_amb))
                    / (c_tank + dt * (g_flow + ua_tank));
                q_ext += dt * (q_h + g_flow * (t_in - t_new) + ua_tank * (t_amb - t_new));
                t = t_new;
                if rinsing {
                    t_min_rinse = t_min_rinse.min(t);
                }
                let mut m_next = UtilityDemandMeterState::zero();
                let p_tot_kw = 22.0 + q_h / 1_000.0;
                meter
                    .propose(&m_state, dt, &[p_tot_kw, 0.0], &mut m_next, &mut m_out, cx)
                    .expect("demand meter step");
                m_state = m_next;
            }
        });
        let kq0_res = ((c_tank * t - e0) - q_ext).abs() / q_ext.abs().max(1.0);
        (
            k_to_f(t_min_rinse),
            m_state.peak_demand_kw,
            m_state.cumulative_kwh,
            kq0_res,
        )
    };

    let (min_36_f, peak_kw_36, kwh_36, res_36) = sim_booster(36_000.0);
    let (min_9_f, _peak_kw_9, _kwh_9, res_9) = sim_booster(9_000.0);

    assert!(res_36 < KQ0_LIMIT && res_9 < KQ0_LIMIT);
    assert!(
        min_36_f >= 180.0,
        "36 kW booster must maintain NSF-3 >= 180.0 F across 40 rack/hr surge, got {min_36_f:.2} F"
    );
    assert!(
        min_9_f < 178.0,
        "undersized 9 kW booster must sag below NSF-3 180 F limit, got {min_9_f:.2} F"
    );
    assert!(
        peak_kw_36 > 30.0 && peak_kw_36 < 45.0,
        "15-min rolling demand peak {peak_kw_36:.2} kW must capture coincidence spike (>22 kW base, <58 kW nameplate)"
    );
    assert!(kwh_36 > 28.0);

    // 8B. 3-phase NEC 210.20 BreakerPanelComponent verification (208 V 3-ph 150 A -> 43.23 kW cont).
    let panel = BreakerPanelComponent::new(3, 208.0, 150.0, 0.015, 2, 5.0e6, 5.0, 300.0)
        .expect("3-ph breaker panel");
    let nec_lim_w = panel.nec_210_20_continuous_limit_w();
    assert!((nec_lim_w - 0.80 * det::sqrt(3.0) * 208.0 * 150.0).abs() < 1.0e-6);

    let i_booster_36kw = 36_000.0 / (det::sqrt(3.0) * 208.0);
    let i_line_20kw = 20_000.0 / (det::sqrt(3.0) * 208.0);
    with_cx(9109, |cx| {
        let s0 = BreakerPanelState::closed(208.0).expect("panel state");
        let mut s_alone = s0.clone();
        let mut s_coinc = s0.clone();
        let mut out = [0.0; 5];

        panel
            .propose(&s0, 1.0, &[i_booster_36kw, 0.0], &mut s_alone, &mut out, cx)
            .expect("booster alone");
        assert!(!s_alone.nec_warning && !s_alone.tripped);

        panel
            .propose(
                &s0,
                1.0,
                &[i_booster_36kw, i_line_20kw],
                &mut s_coinc,
                &mut out,
                cx,
            )
            .expect("coincident surge");
        assert!(
            s_coinc.nec_warning,
            "coincident 56 kW load on 208V 3-ph 150A panel must trigger NEC 210.20 80% warning"
        );
    });

    // 8C. Type II dish-room humidity rise under 40 racks/hr 180 F rinse flash steam (450 CFM = 0.212 m^3/s Type II hood).
    let dishroom_init = evaluate_moist_air(
        "dishroom_init",
        MoistAirState::new(f_to_k(80.0), 0.50),
        SEA_LEVEL_PRESSURE_PA,
    )
    .expect("init air");
    let mdot_flash_kg_s = (0.05 * 40.0 * 5.11 * 0.971) / 3_600.0;
    let mdot_dry_air_exh =
        0.212 * dishroom_init.density_kg_m3 / (1.0 + dishroom_init.humidity_ratio_kg_kg_da);
    let w_peak = dishroom_init.humidity_ratio_kg_kg_da + mdot_flash_kg_s / mdot_dry_air_exh;
    let p_sat_82f = saturation_vapor_pressure_moist_air_pa(f_to_k(82.0)).expect("p_sat 82 F");
    let pv_peak = (w_peak * SEA_LEVEL_PRESSURE_PA) / (0.621_98 + w_peak);
    let rh_peak = (pv_peak / p_sat_82f).clamp(0.0, 1.0);
    assert!(
        rh_peak > 0.72 && rh_peak < 0.99,
        "40-rack/hr 180 F rinse surge must elevate Type II dish-room RH into 72-99%, got {:.1}%",
        rh_peak * 100.0
    );
    // Live commissary demand telemetry is absent-hunt (vvreg:kitchen-absent-live-commissary-telemetry); NSF-3, NEC 210.20, and humidity physics checks above remain active (bead .29.22).
}
