//! Full-stack M08 (`frankensim-7sga6.1.8`) E2E verification executed against
//! all 18 committed `data/matdb/seed-v1/` brass, phosphor-bronze, bearing-bronze,
//! damped-response, and ordered bearing/brass counterface interface decks:
//!   - C26000 Cartridge Brass (70Cu-30Zn):
//!       `brass-c26000-cuzn30-dki-reference` (DKI CuZn30 CW505L: rho, k(T), Cp, CTE, E(T), rho_e, R270/R350)
//!       `brass-70-30-c26000-ho-1978` (Ho et al. 1978 k(T) 200..700 K + MIL-HDBK-698A rho/E/G/nu)
//!       `brass-cartridge-c26000-mil-hdbk-698a`, `brass-cuzn30-annealed-dki`,
//!       `brass-cuzn30-cold-formed-dki`, `brass-c26000-nist-cryogenic`
//!   - C28000 Muntz Metal (60Cu-40Zn):
//!       `brass-c28000-cuzn40-dki-i5-reference` (DKI i.5 CW509L: rho, k, sigma_e, CTE, E, G, sheet/rod)
//!       `brass-muntz-c28000-mil-hdbk-698a` (MIL-HDBK-698A Table XV melting, density_low, k)
//!   - C51000 Phosphor Bronze 5% Grade A:
//!       `phosphor-bronze-c51000-nist-mono177-thermal-elastic` (NIST Mono 177 Ch.20-21 CTE(T), k, G, Cv)
//!       `phosphor-bronze-c51000-nist-mono177` (NIST Mono 177 dynamic E, nu at 295 K)
//!       `phosphor-bronze-5a-mil-hdbk-698a` & `phosphor-bronze-c51000-mil-hdbk-698a`
//!   - C93200 SAE 660 High-Leaded Tin Bearing Bronze:
//!       `bronze-c93200-cusn7zn4pb7-dki-reference` (DKI CuSn7Zn4Pb7-C / C93200: rho, k(T), Cp(T), CTE, E(T), rho_e(T), GS vs GC/GZ)
//!       `bronze-c93200-cda-reference` (CDA reference rho, Cp, k, E at 293.15 K)
//!   - Separate damped-response decks (kept strictly unpooled from static bulk):
//!       `brass-c2600-h-nomura2020`, `brass-yellow-half-hard-damping-nasa-tn-d1467`,
//!       `bronze-gunmetal-damping-rsic508`
//!   - Ordered MR17 bearing-bronze & leaded-brass counterface interfaces:
//!       `kowalski-2025-engjl250-gbz12-bronze-dry-interface` (CC-BY-4.0 n=3 dry COF)
//!       `kowalski-2025-engjl250-gbz12-bronze-gl5-oil-interface` (CC-BY-4.0 n=3 starved GL-5 oil COF)
//!       `nasa-tn-d-2223-4340-high-lead-bronze-journal` (US Gov SAE 4340 / high-lead bronze hexane load limit)
//!       `bougoffa-2024-100cr6-cuzn37pb2-dry-air-interface` & `bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil-interface`
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> real physical consumers (`fs_plate` DKT FEM, `fs_thermal::building_envelope` steady nonlinear Kirchhoff
//!    conduction & SDIRK2 transient diffusion, thermal bushing expansion, ordered dry/oil friction dissipation)
//!    plus strict refusal of friction/wear queries on bulk C93200 bronze, missing-Cp transient refusals,
//!    damping-vs-bulk separation, swapped-surface identity checks, and out-of-domain refusals.

#![deny(unsafe_code)]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    InterfaceSystemCard, MaterialStateId, NormalizedInterfacePack, NormalizedMaterialCardPack,
    NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes};
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, SPECIFIC_HEAT_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const C26000_DKI: &str = "brass-c26000-cuzn30-dki-reference";
const C26000_HO: &str = "brass-70-30-c26000-ho-1978";
const C26000_MIL: &str = "brass-cartridge-c26000-mil-hdbk-698a";
const C26000_DKI_ANN: &str = "brass-cuzn30-annealed-dki";
const C26000_DKI_CW: &str = "brass-cuzn30-cold-formed-dki";
const C26000_NIST_CRYO: &str = "brass-c26000-nist-cryogenic";
const C28000_DKI: &str = "brass-c28000-cuzn40-dki-i5-reference";
const C28000_MIL: &str = "brass-muntz-c28000-mil-hdbk-698a";
const C51000_MONO177_TE: &str = "phosphor-bronze-c51000-nist-mono177-thermal-elastic";
const C51000_MONO177_EL: &str = "phosphor-bronze-c51000-nist-mono177";
const C51000_MIL_5A: &str = "phosphor-bronze-5a-mil-hdbk-698a";
const C51000_MIL_TH: &str = "phosphor-bronze-c51000-mil-hdbk-698a";
const C93200_DKI: &str = "bronze-c93200-cusn7zn4pb7-dki-reference";
const C93200_CDA: &str = "bronze-c93200-cda-reference";
const DAMP_NOMURA: &str = "brass-c2600-h-nomura2020";
const DAMP_NASA: &str = "brass-yellow-half-hard-damping-nasa-tn-d1467";
const DAMP_RSIC: &str = "bronze-gunmetal-damping-rsic508";

const IFACE_KOWALSKI_DRY: &str = "kowalski-2025-engjl250-gbz12-bronze-dry-interface";
const IFACE_KOWALSKI_OIL: &str = "kowalski-2025-engjl250-gbz12-bronze-gl5-oil-interface";
const IFACE_NASA_JOURNAL_DIR: &str = "nasa-tn-d-2223-4340-high-lead-bronze-journal";
const IFACE_NASA_JOURNAL_ID: &str =
    "nasa-tn-d-2223-sae-4340-high-lead-bronze-hexane-journal-interface";
const IFACE_BOUGOFFA_DRY: &str = "bougoffa-2024-100cr6-cuzn37pb2-dry-air-interface";
const IFACE_BOUGOFFA_OIL: &str = "bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil-interface";

const INV_TEMP_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
const K_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
const RES_DIMS: Dims = Dims([3, 1, -3, 0, -2, 0]);
const COND_E_DIMS: Dims = Dims([-3, -1, 3, 0, 2, 0]);

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn temp_dir(label: &str) -> PathBuf {
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-m08-{label}-{}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn compile_property_pack(scratch: &Path, slug: &str) -> NormalizedPack {
    let root = workspace_root();
    let xtask = root.join("target/debug/xtask");
    assert!(xtask.is_file(), "expected built xtask at {}", xtask.display());
    let manifest = root.join("data/matdb/seed-v1").join(slug).join("manifest.tsv");
    let out = scratch.join(format!("{slug}.fsmcdpk"));
    let output = Command::new(&xtask)
        .current_dir(&root)
        .args(["matdb-pack", "--manifest"])
        .arg(&manifest)
        .arg("--out")
        .arg(&out)
        .output()
        .expect("run xtask matdb-pack");
    assert!(
        output.status.success(),
        "xtask matdb-pack failed for {slug}: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out).expect("read compiled pack");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode pack");
    let verified = NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), slug);
    verified
}

fn compile_interface_pack(scratch: &Path, dir_slug: &str, expected_id: &str) -> NormalizedInterfacePack {
    let root = workspace_root();
    let xtask = root.join("target/debug/xtask");
    assert!(xtask.is_file(), "expected built xtask at {}", xtask.display());
    let manifest = root.join("data/matdb/seed-v1").join(dir_slug).join("manifest.tsv");
    let out = scratch.join(format!("{dir_slug}.fsifpk"));
    let output = Command::new(&xtask)
        .current_dir(&root)
        .args(["matdb-pack", "--manifest"])
        .arg(&manifest)
        .arg("--out")
        .arg(&out)
        .output()
        .expect("run xtask matdb-pack interface");
    assert!(
        output.status.success(),
        "xtask matdb-pack interface failed for {dir_slug}: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out).expect("read compiled interface pack");
    let decoded = NormalizedInterfacePack::from_bytes(&bytes).expect("decode interface pack");
    let verified = NormalizedInterfacePack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify interface pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), expected_id);
    verified
}

fn wrap_as_material_card(pack: &NormalizedPack, state_id: &str, condition: &str) -> CatalogPack {
    let card = NormalizedMaterialCardPack::new(
        MaterialStateId {
            chemistry: state_id.into(),
            phase: "solid".into(),
            process: condition.into(),
            revision: 0,
        },
        pack.clone(),
    )
    .expect("wrap material card");
    CatalogPack::MaterialCard(card)
}

fn build_reopened_m08_store(label: &str) -> MaterialStore {
    let scratch = temp_dir(label);
    let db_path = scratch.join("m08.sqlite");
    let db_str = db_path.to_str().expect("utf8 db path").to_string();

    let bulk_specs = [
        (C26000_DKI, "brass-c26000-dki", "wrought-cuzn30-cw505l-dki"),
        (C26000_HO, "brass-c26000-ho", "cu30zn-ho1978-mil698a"),
        (C26000_MIL, "brass-c26000-mil", "cartridge-brass-260-mil698a"),
        (C26000_DKI_ANN, "brass-c26000-dki-ann", "annealed-cuzn30-dki"),
        (C26000_DKI_CW, "brass-c26000-dki-cw", "cold-formed-cuzn30-dki"),
        (C26000_NIST_CRYO, "brass-c26000-nist-cryo", "cryogenic-77k-nist"),
        (C28000_DKI, "brass-c28000-dki", "wrought-cuzn40-cw509l-dki-i5"),
        (C28000_MIL, "brass-c28000-mil", "muntz-metal-280-mil698a"),
        (C51000_MONO177_TE, "bronze-c51000-mono177-te", "nist-mono177-thermal-elastic"),
        (C51000_MONO177_EL, "bronze-c51000-mono177-el", "nist-mono177-annealed-dynamic"),
        (C51000_MIL_5A, "bronze-c51000-mil-5a", "phosphor-bronze-5a-mil698a"),
        (C51000_MIL_TH, "bronze-c51000-mil-th", "phosphor-bronze-510-thermal-mil698a"),
        (C93200_DKI, "bronze-c93200-dki", "cusn7zn4pb7-c-cc493k-dki"),
        (C93200_CDA, "bronze-c93200-cda", "high-leaded-tin-bronze-cda"),
        (DAMP_NOMURA, "brass-c2600h-nomura-damp", "rolled-c2600h-internal-friction"),
        (DAMP_NASA, "brass-yellow-nasa-damp", "half-hard-yellow-brass-tn-d1467"),
        (DAMP_RSIC, "bronze-gunmetal-rsic-damp", "gunmetal-rsic508-damping"),
    ];
    let iface_specs = [
        (IFACE_KOWALSKI_DRY, IFACE_KOWALSKI_DRY),
        (IFACE_KOWALSKI_OIL, IFACE_KOWALSKI_OIL),
        (IFACE_NASA_JOURNAL_DIR, IFACE_NASA_JOURNAL_ID),
        (IFACE_BOUGOFFA_DRY, IFACE_BOUGOFFA_DRY),
        (IFACE_BOUGOFFA_OIL, IFACE_BOUGOFFA_OIL),
    ];

    let mut expected_hashes: Vec<(String, ContentHash)> = Vec::new();
    {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog: Vec<CatalogPack> = Vec::new();
        for &(slug, state_id, cond) in &bulk_specs {
            let p = compile_property_pack(&scratch, slug);
            let card = wrap_as_material_card(&p, state_id, cond);
            expected_hashes.push((slug.to_string(), card.content_hash()));
            catalog.push(card);
        }
        for &(dir_slug, pack_id) in &iface_specs {
            let ip = compile_interface_pack(&scratch, dir_slug, pack_id);
            expected_hashes.push((pack_id.to_string(), ip.content_hash()));
            catalog.push(CatalogPack::Interface(ip));
        }
        store.ingest_bundle(&catalog).expect("ingest M08 bundle");
        store.seal_corpus().expect("seal corpus");
    }

    let reopened = MaterialStore::open(&db_str).expect("reopen M08 store");
    reopened.require_sealed().expect("reopened store must be sealed");
    for (pack_id, expected_hash) in &expected_hashes {
        reopened.verify_index(pack_id).expect("verify index");
        let loaded = reopened.load_catalog_pack(pack_id).expect("load pack");
        assert_eq!(loaded.content_hash(), *expected_hash, "hash drift for {pack_id}");
    }
    reopened
}

fn load_pack(store: &MaterialStore, pack_id: &str) -> NormalizedPack {
    match store
        .load_catalog_pack(pack_id)
        .unwrap_or_else(|e| panic!("load {pack_id}: {e:?}"))
    {
        CatalogPack::MaterialCard(cp) => cp.claims_pack().clone(),
        CatalogPack::Properties(p) => p,
        other => panic!("expected material pack for {pack_id}, got {other:?}"),
    }
}

fn load_iface(store: &MaterialStore, pack_id: &str) -> InterfaceSystemCard {
    match store
        .load_catalog_pack(pack_id)
        .unwrap_or_else(|e| panic!("load {pack_id}: {e:?}"))
    {
        CatalogPack::Interface(ip) => ip.card().clone(),
        other => panic!("expected interface pack for {pack_id}, got {other:?}"),
    }
}

fn query_val(pack: &NormalizedPack, key: &PropertyKey, q: &QueryPoint) -> f64 {
    let ans = pack
        .claims()
        .query_typed(key, q, SelectionPolicy::SingleClaimOnly)
        .unwrap_or_else(|e| panic!("query {} on {}: {e:?}", key.name(), pack.pack_id()));
    pack.claims()
        .verify_receipt(&ans.receipt)
        .expect("verify receipt");
    ans.evidence.value.value
}

fn with_dimless(mut q: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(name, value) in pairs {
        q = q
            .with_quantity(name, QuantitySpec::dimensional(Dims::NONE), value)
            .expect("dimless axis");
    }
    q
}

fn eng_ref_q(temp_k: f64) -> QueryPoint {
    with_dimless(QueryPoint::new(), &[("engineering-reference-model", 1.0)])
        .with_quantity("temperature", abs_temp_spec(), temp_k)
        .expect("temperature axis")
}

fn c93200_cda_q(temp_k: f64) -> QueryPoint {
    with_dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-temperatures-matched", 0.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("temperature axis")
}

fn with_cx<T>(seed: u64, f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: seed,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

#[test]
fn m08_store_reopen_discover_four_alloys_and_damping_isolation() {
    let store = build_reopened_m08_store("discover-and-audit");

    let rho_key = PropertyKey::new("density", DENSITY_DIMS);
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);
    let e_key = PropertyKey::new("young-modulus", Pressure::DIMS);
    let g_key = PropertyKey::new("shear-modulus", Pressure::DIMS);
    let cte_inst_key = PropertyKey::new("linear-thermal-expansion-coefficient", INV_TEMP_DIMS);
    let cte_mean_key = PropertyKey::new("mean-linear-thermal-expansion-coefficient", INV_TEMP_DIMS);
    let cv_key = PropertyKey::new("isochoric-specific-heat-capacity", SPECIFIC_HEAT_DIMS);
    let res_key = PropertyKey::new("electrical-resistivity", RES_DIMS);
    let cond_e_key = PropertyKey::new("electrical-conductivity", COND_E_DIMS);
    let rm_min_key = PropertyKey::new("tensile-strength-min", Pressure::DIMS);
    let a50_min_key = PropertyKey::new("elongation-a50-min", Dims::NONE);

    // 1. SQL discover() for complete bulk room-temperature mechanical + steady-thermal candidates.
    let registry = LawRegistry::new();
    let disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![rho_key.clone(), k_key.clone(), e_key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(eng_ref_q(293.15)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover complete bulk alloys");
    let complete_ids: Vec<&str> = disc
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert!(complete_ids.contains(&C28000_DKI), "expected C28000_DKI in {complete_ids:?}");
    assert!(complete_ids.contains(&C93200_DKI), "expected C93200_DKI in {complete_ids:?}");
    // C26000_DKI requires temper-state for young-modulus so it must report Partial
    // (density + k supported, young-modulus refused without temper-state — never silently merging annealed & cold-formed!).
    let c26000_cand = disc
        .candidates
        .iter()
        .find(|c| c.pack.pack_id == C26000_DKI)
        .expect("C26000_DKI candidate");
    assert_eq!(c26000_cand.status, DiscoveryStatus::Partial);

    // Supplying explicit temper-state=1 (annealed R270) resolves all three properties, and
    // SQL discover() honestly flags UnprovenConditions because DKI's grade-level density and
    // thermal conductivity do not declare temper-state dependence.
    let q_c26_ann = with_dimless(eng_ref_q(293.15), &[("temper-state", 1.0)]);
    let disc_ann_mixed = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![rho_key.clone(), k_key.clone(), e_key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_c26_ann.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover annealed C26000 with grade-level rho/k");
    let c26000_ann_mixed = disc_ann_mixed
        .candidates
        .iter()
        .find(|c| c.pack.pack_id == C26000_DKI)
        .expect("C26000_DKI mixed candidate");
    assert_eq!(c26000_ann_mixed.status, DiscoveryStatus::UnprovenConditions);

    // Querying strictly temper-qualified properties with temper-state=1 yields DiscoveryStatus::Complete!
    let disc_ann_temper = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    e_key.clone(),
                    res_key.clone(),
                    rm_min_key.clone(),
                    a50_min_key.clone(),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_c26_ann.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover temper-qualified C26000 R270");
    let complete_ann_temper: Vec<&str> = disc_ann_temper
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_ann_temper, vec![C26000_DKI]);

    let c26000 = load_pack(&store, C26000_DKI);
    let q_c26_cw = with_dimless(eng_ref_q(293.15), &[("temper-state", 2.0)]);
    assert!((query_val(&c26000, &rho_key, &eng_ref_q(293.15)) - 8550.0).abs() < 1e-12);
    assert!((query_val(&c26000, &k_key, &eng_ref_q(293.15)) - 121.0).abs() < 1e-12);
    assert!((query_val(&c26000, &cp_key, &eng_ref_q(293.15)) - 377.0).abs() < 1e-12);
    assert!((query_val(&c26000, &e_key, &q_c26_ann) - 115.0e9).abs() < 1.0);
    assert!((query_val(&c26000, &res_key, &q_c26_ann) - 6.2e-8).abs() < 1e-15);
    assert!((query_val(&c26000, &res_key, &q_c26_cw) - 7.7e-8).abs() < 1e-15);
    assert!((query_val(&c26000, &rm_min_key, &q_c26_ann) - 270.0e6).abs() < 1.0);
    assert!((query_val(&c26000, &rm_min_key, &q_c26_cw) - 350.0e6).abs() < 1.0);
    assert!((query_val(&c26000, &a50_min_key, &q_c26_ann) - 0.40).abs() < 1e-12);
    assert!((query_val(&c26000, &a50_min_key, &q_c26_cw) - 0.21).abs() < 1e-12);

    // Cross-check C26000 DKI k=121 vs Ho 1978 k(300 K)=122 W/(m K) (within 1%!)
    let c26000_ho = load_pack(&store, C26000_HO);
    let k_ho_300 = c26000_ho
        .claims()
        .query_typed(
            &k_key,
            &QueryPoint::new().with_quantity("temperature", abs_temp_spec(), 300.0).unwrap(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("Ho 1978 k at 300 K");
    assert!((k_ho_300.evidence.value.value - 122.0).abs() < 1e-12);
    assert_eq!(
        k_ho_300.evidence.value.uncertainty,
        UncertaintyModel::Range {
            half_width: 0.10,
            relative: true,
        }
    );
    // Cold-formed DKI sibling holds range endpoints [99, 115] GPa without averaging.
    let c26000_cw_sib = load_pack(&store, C26000_DKI_CW);
    let q_t293 = QueryPoint::new().with_quantity("T", abs_temp_spec(), 293.15).unwrap();
    assert!(
        (query_val(&c26000_cw_sib, &PropertyKey::new("young_modulus_printed_range_low", Pressure::DIMS), &q_t293) - 99.0e9).abs() < 1.0
    );
    assert!(
        (query_val(&c26000_cw_sib, &PropertyKey::new("young_modulus_printed_range_high", Pressure::DIMS), &q_t293) - 115.0e9).abs() < 1.0
    );

    // 2. C28000 Muntz metal DKI i.5 vs MIL-HDBK-698A cross-check & strict Cp omission.
    let c28000_dki = load_pack(&store, C28000_DKI);
    let c28000_mil = load_pack(&store, C28000_MIL);
    assert!((query_val(&c28000_dki, &rho_key, &eng_ref_q(293.15)) - 8400.0).abs() < 1e-12);
    assert!((query_val(&c28000_dki, &k_key, &eng_ref_q(293.15)) - 117.0).abs() < 1e-12);
    assert!((query_val(&c28000_dki, &cond_e_key, &eng_ref_q(293.15)) - 1.50e7).abs() < 1.0);
    assert!((query_val(&c28000_dki, &e_key, &eng_ref_q(293.15)) - 102.0e9).abs() < 1.0);
    assert!((query_val(&c28000_dki, &g_key, &eng_ref_q(293.15)) - 37.0e9).abs() < 1.0);
    let k_c28_mil = query_val(
        &c28000_mil,
        &PropertyKey::new("thermal_conductivity", K_DIMS),
        &QueryPoint::new().with("temperature", 293.0).unwrap(),
    );
    assert!((k_c28_mil - 122.9).abs() < 1e-12);
    // C28000 DKI i.5 explicitly omits a fabricated Cp scalar.
    assert!(c28000_dki.claims().query_typed(&cp_key, &eng_ref_q(293.15), SelectionPolicy::SingleClaimOnly).is_err());

    // 3. C51000 NIST Monograph 177 Ch. 20-21: Clark CTE curve, Eq. (21-10) k, Eq. (20-2) G, Cv != Cp!
    let c510_te = load_pack(&store, C51000_MONO177_TE);
    let q_c510_cte = |t: f64| {
        with_dimless(
            QueryPoint::new(),
            &[
                ("tin-mass-fraction", 0.0485),
                ("phosphorus-mass-fraction", 0.0018),
                ("cold-work-percent", 85.0),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), t)
        .unwrap()
    };
    assert!((query_val(&c510_te, &cte_inst_key, &q_c510_cte(293.0)) - 1.699e-5).abs() < 1e-15);
    assert!((query_val(&c510_te, &cte_inst_key, &q_c510_cte(20.0)) - 4.6e-7).abs() < 1e-15);
    // Extrapolated 10 K omitted from measured curve -> must refuse!
    assert!(c510_te.claims().query_typed(&cte_inst_key, &q_c510_cte(10.0), SelectionPolicy::SingleClaimOnly).is_err());

    let q_c510_k_nom = with_dimless(
        QueryPoint::new(),
        &[
            ("tin-mass-fraction", 0.05),
            ("phosphorus-mass-fraction", 0.002),
            ("cold-work-percent", 0.0),
            ("engineering-reference-model", 1.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), 295.0)
    .unwrap();
    let k_c510_fit = c510_te
        .claims()
        .query_typed(&k_key, &q_c510_k_nom, SelectionPolicy::SingleClaimOnly)
        .expect("Eq 21-10 nominal k");
    let k_eq21_10 = 549.2 + 109.9 * 5.0 - 2.447 * 25.0 - 425.6 * 5.0_f64.sqrt() - 99.72 * 0.20;
    assert!((k_c510_fit.evidence.value.value - k_eq21_10).abs() < 1e-12);
    assert_eq!(
        k_c510_fit.evidence.value.uncertainty,
        UncertaintyModel::Range {
            half_width: 6.9,
            relative: false,
        }
    );

    let q_c510_g_nom = with_dimless(
        QueryPoint::new(),
        &[
            ("tin-mass-fraction", 0.05),
            ("cold-work-percent", 0.0),
            ("engineering-reference-model", 1.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), 295.0)
    .unwrap();
    let g_c510_fit = c510_te
        .claims()
        .query_typed(&g_key, &q_c510_g_nom, SelectionPolicy::SingleClaimOnly)
        .expect("Eq 20-2 nominal G");
    assert!((g_c510_fit.evidence.value.value - 42.865e9).abs() < 1.0);
    assert_eq!(
        g_c510_fit.evidence.value.uncertainty,
        UncertaintyModel::Range {
            half_width: 2.78e9,
            relative: false,
        }
    );

    let q_c510_cv = |t: f64| {
        with_dimless(
            QueryPoint::new(),
            &[("tin-mass-fraction", 0.05), ("engineering-reference-model", 1.0)],
        )
        .with_quantity("temperature", abs_temp_spec(), t)
        .unwrap()
    };
    assert!((query_val(&c510_te, &cv_key, &q_c510_cv(4.0)) - 0.09614).abs() < 1e-12);
    assert!((query_val(&c510_te, &cv_key, &q_c510_cv(77.0)) - 175.3).abs() < 1e-12);
    assert!((query_val(&c510_te, &cv_key, &q_c510_cv(295.0)) - 356.71).abs() < 1e-12);
    // Isochoric Cv must NOT satisfy an isobaric Cp query!
    assert!(c510_te.claims().query_typed(&cp_key, &q_c510_cv(295.0), SelectionPolicy::SingleClaimOnly).is_err());

    // 4. C93200 DKI vs CDA agreement and GS vs GC/GZ casting-process separation.
    let c932_dki = load_pack(&store, C93200_DKI);
    let c932_cda = load_pack(&store, C93200_CDA);
    let rho_932_dki = query_val(&c932_dki, &rho_key, &eng_ref_q(293.15));
    let rho_932_cda = query_val(&c932_cda, &rho_key, &c93200_cda_q(293.15));
    let cp_932_dki = query_val(&c932_dki, &cp_key, &eng_ref_q(293.15));
    let cp_932_cda = query_val(&c932_cda, &cp_key, &c93200_cda_q(293.15));
    let e_932_dki = query_val(&c932_dki, &e_key, &eng_ref_q(293.15));
    let e_932_cda = query_val(&c932_cda, &e_key, &c93200_cda_q(293.15));
    assert!(((rho_932_dki - rho_932_cda) / rho_932_cda).abs() < 0.01);
    assert!(((cp_932_dki - cp_932_cda) / cp_932_cda).abs() < 0.01);
    assert!(((e_932_dki - e_932_cda) / e_932_cda).abs() < 0.012);
    let rm_gs = query_val(&c932_dki, &rm_min_key, &with_dimless(eng_ref_q(293.15), &[("cast-process", 1.0)]));
    let rm_gc = query_val(&c932_dki, &rm_min_key, &with_dimless(eng_ref_q(293.15), &[("cast-process", 2.0)]));
    assert!((rm_gs - 230.0e6).abs() < 1.0 && (rm_gc - 260.0e6).abs() < 1.0);
    // Mean CTE at 20..100 C = 18.0e-6 K^-1
    let q_cte_100 = with_dimless(QueryPoint::new(), &[("engineering-reference-model", 1.0)])
        .with_quantity("source-reference-temperature", abs_temp_spec(), 293.15)
        .unwrap()
        .with_quantity("source-range-end-temperature", abs_temp_spec(), 373.15)
        .unwrap();
    assert!((query_val(&c932_dki, &cte_mean_key, &q_cte_100) - 1.80e-5).abs() < 1e-15);

    // 5. Strict damping-response isolation: Nomura (2020), NASA TN D-1467, RSIC-508 stay separate!
    let nomura = load_pack(&store, DAMP_NOMURA);
    let nasa_damp = load_pack(&store, DAMP_NASA);
    let rsic_damp = load_pack(&store, DAMP_RSIC);
    let qi_305 = query_val(
        &nomura,
        &PropertyKey::new("internal_friction", Dims::NONE),
        &QueryPoint::new().with_quantity("T", abs_temp_spec(), 305.0).unwrap(),
    );
    assert!((qi_305 - 0.00205).abs() < 1e-12);
    let g_50hz = query_val(
        &nasa_damp,
        &PropertyKey::new("specimen_loss_factor_10ksi_50hz", Dims::NONE),
        &QueryPoint::new()
            .with("frequency", 50.0)
            .unwrap()
            .with("stress_amplitude", 68.94757293168e6)
            .unwrap(),
    );
    assert!((g_50hz - 0.00476).abs() < 1e-12);
    let psi_gun = query_val(
        &rsic_damp,
        &PropertyKey::new("specific_damping_capacity_5ksi_shear", Dims::NONE),
        &QueryPoint::new()
            .with("temperature", 293.0)
            .unwrap()
            .with("surface_shear_stress", 34.47378646584e6)
            .unwrap(),
    );
    assert!((psi_gun - 0.0094).abs() < 1e-12);
    // Damping packs do NOT claim bulk conductivity/density, and bulk packs refuse internal_friction!
    assert!(nomura.claims().query_typed(&k_key, &eng_ref_q(305.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(
        c26000
            .claims()
            .query_typed(&PropertyKey::new("internal_friction", Dims::NONE), &q_c26_ann, SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    assert!(
        c932_dki
            .claims()
            .query_typed(&PropertyKey::new("internal_friction", Dims::NONE), &eng_ref_q(293.15), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    println!(
        "m08_audit: C26000(k={:.0}/{:.0},Cp=377,E=115GPa) C28000(k=117/{:.1},E=102,G=37GPa) C51000(k_fit={:.2}+/-6.9,G={:.2}+/-2.78GPa,Cv295=356.71) C93200(E={:.1}/{:.2}GPa,Cp={:.0}/{:.1},GS/GC=230/260MPa) damp_Q^-1={:.5}",
        121.0,
        k_ho_300.evidence.value.value,
        k_c28_mil,
        k_c510_fit.evidence.value.value,
        g_c510_fit.evidence.value.value / 1e9,
        e_932_dki / 1e9,
        e_932_cda / 1e9,
        cp_932_dki,
        cp_932_cda,
        qi_305
    );
}

#[test]
fn m08_plate_bending_modal_and_thermal_expansion_across_c26000_c28000_c51000_c93200() {
    let store = build_reopened_m08_store("plate-and-cte");

    let c260_ho = load_pack(&store, C26000_HO);
    let c280_dki = load_pack(&store, C28000_DKI);
    let c510_mil = load_pack(&store, C51000_MIL_5A);
    let c510_mono_el = load_pack(&store, C51000_MONO177_EL);
    let c510_mono_te = load_pack(&store, C51000_MONO177_TE);
    let c932_dki = load_pack(&store, C93200_DKI);

    let rho_key = PropertyKey::new("density", DENSITY_DIMS);
    let e_key = PropertyKey::new("young-modulus", Pressure::DIMS);
    let g_key = PropertyKey::new("shear-modulus", Pressure::DIMS);
    let nu_key = PropertyKey::new("poisson-ratio", Dims::NONE);

    // 1. Query elastic + density parameters across all 4 M08 alloys without pooling incompatible sources.
    let q_ho_293 = QueryPoint::new().with_quantity("temperature", abs_temp_spec(), 293.15).unwrap();
    let (e_260, nu_260, rho_260) = (
        query_val(&c260_ho, &e_key, &q_ho_293),
        query_val(&c260_ho, &nu_key, &q_ho_293),
        query_val(&c260_ho, &rho_key, &q_ho_293),
    );
    let (e_280, g_280, rho_280) = (
        query_val(&c280_dki, &e_key, &eng_ref_q(293.15)),
        query_val(&c280_dki, &g_key, &eng_ref_q(293.15)),
        query_val(&c280_dki, &rho_key, &eng_ref_q(293.15)),
    );
    let nu_280 = e_280 / (2.0 * g_280) - 1.0; // isotropic closure from E=102, G=37 -> 0.3784

    let q_mil_293 = QueryPoint::new().with("temperature", 293.0).unwrap();
    let (e_510_w, g_510_w, rho_510) = (
        query_val(&c510_mil, &PropertyKey::new("young_modulus", Pressure::DIMS), &q_mil_293),
        query_val(&c510_mil, &PropertyKey::new("shear_modulus", Pressure::DIMS), &q_mil_293),
        query_val(&c510_mil, &rho_key, &q_mil_293),
    );
    let nu_510_w = e_510_w / (2.0 * g_510_w) - 1.0;

    let q_mono_295 = QueryPoint::new().with("temperature", 295.0).unwrap();
    let e_510_dyn = query_val(&c510_mono_el, &PropertyKey::new("young_modulus", Pressure::DIMS), &q_mono_295);
    let nu_510_dyn = query_val(&c510_mono_el, &PropertyKey::new("poisson_ratio", Dims::NONE), &q_mono_295);

    let rho_932 = query_val(&c932_dki, &rho_key, &eng_ref_q(293.15));
    let e_932_20c = query_val(&c932_dki, &e_key, &eng_ref_q(293.15));
    let e_932_300c = query_val(&c932_dki, &e_key, &eng_ref_q(573.15));
    // C93200 DKI explicitly omits Poisson ratio; verify refusal before applying a declared nominal nu=0.34 for modal comparison.
    assert!(c932_dki.claims().query_typed(&nu_key, &eng_ref_q(293.15), SelectionPolicy::SingleClaimOnly).is_err());

    // 2. Real fs_plate DKT isotropic bending/modal eigenfrequencies (0.5 m x 0.5 m x 5 mm simply supported plate).
    let (lx, ly, h) = (0.50_f64, 0.50_f64, 0.005_f64);
    let mesh = PlateMesh::rectangle(lx, ly, 8, 8);
    let boundary = PlateMesh::rectangle_boundary(8, 8);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };

    let solve_mode = |e: f64, nu: f64, rho: f64| -> (f64, f64) {
        let sec = PlateSection::isotropic(e, nu, h, rho).expect("isotropic plate");
        let d = e * h * h * h / (12.0 * (1.0 - nu * nu));
        let f_exact = 0.5 * PI * (d / (rho * h)).sqrt() * (1.0 / (lx * lx) + 1.0 / (ly * ly));
        let w = 2.0 * PI * f_exact;
        let sys = assemble(&mesh, &sec, &boundary, &[], &opts).expect("assemble");
        let sol = modes(&sys, (0.5 * w * w, 1.5 * w * w), &SliceOptions::default()).expect("modes");
        let f_fem = sol.modes[0].lambda.sqrt() / (2.0 * PI);
        assert!(
            ((f_fem - f_exact) / f_exact).abs() < 0.015,
            "DKT FEM {f_fem:.3} Hz vs Kirchhoff oracle {f_exact:.3} Hz"
        );
        (f_fem, f_exact)
    };

    let (f_260, _) = solve_mode(e_260, nu_260, rho_260);
    let (f_280, _) = solve_mode(e_280, nu_280, rho_280);
    let (f_510_w, _) = solve_mode(e_510_w, nu_510_w, rho_510);
    let (f_510_dyn, _) = solve_mode(e_510_dyn, nu_510_dyn, rho_510);
    let (f_932_20c, _) = solve_mode(e_932_20c, 0.34, rho_932);
    let (f_932_300c, _) = solve_mode(e_932_300c, 0.34, rho_932);

    // Physical ordering assertions:
    // - NIST Mono 177 annealed dynamic C51000 (E=118.2 GPa, nu=0.344) is stiffer than MIL-HDBK-698A wrought (110.3 GPa)
    assert!(f_510_dyn > f_510_w);
    // - C26000 (rho=8525, E=110.3 GPa) rings higher than heavier, lower-modulus C93200 bearing bronze (rho=8830, E=101 GPa)
    assert!(f_260 > f_932_20c);
    // - C93200 elevated-temperature softening (101 -> 85 GPa from 20 C to 300 C) drops f_11 by exact sqrt(85/101)
    let ratio_fem = f_932_300c / f_932_20c;
    let ratio_exact = (85.0_f64 / 101.0_f64).sqrt();
    assert!((ratio_fem - ratio_exact).abs() < 1e-4, "C93200 thermal softening {ratio_fem} vs {ratio_exact}");

    // 3. Thermal expansion across all 4 grades + C51000 cryogenic contraction integral + C93200 bushing clearance!
    let cte_mean_key = PropertyKey::new("mean-linear-thermal-expansion-coefficient", INV_TEMP_DIMS);
    let cte_inst_key = PropertyKey::new("linear-thermal-expansion-coefficient", INV_TEMP_DIMS);
    let interval_q = |t0: f64, t1: f64| {
        with_dimless(QueryPoint::new(), &[("engineering-reference-model", 1.0)])
            .with_quantity("source-reference-temperature", abs_temp_spec(), t0)
            .unwrap()
            .with_quantity("source-range-end-temperature", abs_temp_spec(), t1)
            .unwrap()
    };
    let c260_dki = load_pack(&store, C26000_DKI);
    let alpha_260 = query_val(&c260_dki, &cte_mean_key, &interval_q(293.15, 373.15)); // 19.0 ppm/K (20-100 C)
    let alpha_280 = query_val(&c280_dki, &cte_mean_key, &interval_q(293.15, 473.15)); // 20.3 ppm/K (20-200 C)
    let alpha_932_100 = query_val(&c932_dki, &cte_mean_key, &interval_q(293.15, 373.15)); // 18.0 ppm/K (20-100 C)
    let alpha_932_500 = query_val(&c932_dki, &cte_mean_key, &interval_q(293.15, 773.15)); // 19.5 ppm/K (20-500 C)
    assert!(alpha_280 > alpha_260 && alpha_260 > alpha_932_100 && alpha_932_500 > alpha_932_100);

    // Integrate C51000 cold-worked Clark (1968) instantaneous alpha(T) from 77 K to 293 K (trapezoid on knots)
    let c510_knots = [77.0_f64, 80.0, 90.0, 100.0, 120.0, 140.0, 160.0, 180.0, 200.0, 220.0, 240.0, 260.0, 273.0, 280.0, 293.0];
    let q_c510 = |t: f64| {
        with_dimless(
            QueryPoint::new(),
            &[
                ("tin-mass-fraction", 0.0485),
                ("phosphorus-mass-fraction", 0.0018),
                ("cold-work-percent", 85.0),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), t)
        .unwrap()
    };
    let c510_vals: Vec<f64> = c510_knots.iter().map(|&t| query_val(&c510_mono_te, &cte_inst_key, &q_c510(t))).collect();
    let dl_over_l_77_293: f64 = c510_knots
        .windows(2)
        .zip(c510_vals.windows(2))
        .map(|(t, a)| 0.5 * (a[0] + a[1]) * (t[1] - t[0]))
        .sum();
    let mean_alpha_77_293 = dl_over_l_77_293 / (293.0 - 77.0);
    // NIST Monograph 177 Table 21.7 reports mean expansion at 80 K = 14.27 ppm/K, 70 K = 13.99 ppm/K!
    assert!(
        (mean_alpha_77_293 - 1.42e-5).abs() < 4e-7,
        "C51000 integrated mean CTE 77..293 K = {:.3e} vs NIST Table 21.7 ~1.42e-5",
        mean_alpha_77_293
    );

    // Differential radial thermal growth of a 50 mm bore C93200 bronze bushing over +80 K vs 11.5 ppm/K steel shaft:
    let d_bore = 0.050_f64;
    let delta_clearance_m = d_bore * (alpha_932_100 - 11.5e-6) * 80.0;
    assert!((delta_clearance_m - 26.0e-6).abs() < 1e-9);

    println!(
        "m08_plate_cte: f11_Hz(C26000={:.2}, C28000={:.2}, C51000_mil={:.2}, C51000_mono177={:.2}, C93200_20C={:.2}->300C={:.2}) | C51000_77..293K_mean_CTE={:.2}ppm/K | C93200_50mm_bushing_+80K_dCl={:.1}um",
        f_260, f_280, f_510_w, f_510_dyn, f_932_20c, f_932_300c, mean_alpha_77_293 * 1e6, delta_clearance_m * 1e6
    );
}

#[test]
fn m08_thermal_kirchhoff_conduction_transient_diffusion_and_missing_cp_refusals() {
    let store = build_reopened_m08_store("thermal-and-transient");
    let c260_ho = load_pack(&store, C26000_HO);
    let c260_dki = load_pack(&store, C26000_DKI);
    let c280_dki = load_pack(&store, C28000_DKI);
    let c510_te = load_pack(&store, C51000_MONO177_TE);
    let c932_dki = load_pack(&store, C93200_DKI);

    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let rho_key = PropertyKey::new("density", DENSITY_DIMS);
    let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);

    with_cx(0x808, |cx| {
        let cfg = EnvelopeSolveConfig::default();

        // 1. Steady nonlinear Kirchhoff conduction across a 40 mm slab (300 K -> 550 K):
        //    both C26000 (Ho 1978, k increases 122 -> 154 W/mK) and C93200 (DKI, k increases 64.7 -> 89.7 W/mK)
        //    have dk/dT > 0, so T(x) is CONCAVE DOWN (T_mid > 425 K) and q_C26000 > 1.7 * q_C93200!
        let l_slab = 0.040_f64;
        let (t_hot, t_cold) = (550.0_f64, 300.0_f64);

        let c260_layer = EnvelopeLayerSpec {
            name: "c26000-ho1978".into(),
            thickness_m: l_slab,
            cells: 40,
            pack: c260_ho.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: QueryPoint::new(),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let c932_layer = EnvelopeLayerSpec {
            name: "c93200-dki".into(),
            thickness_m: l_slab,
            cells: 40,
            pack: c932_dki.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: with_dimless(QueryPoint::new(), &[("engineering-reference-model", 1.0)]),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };

        let st_260 = solve_steady_layered_wall(
            &[c260_layer],
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: t_hot },
            WallFaceBoundary::Dirichlet { temperature_k: t_cold },
            &cfg,
            cx,
        )
        .expect("C26000 steady nonlinear Kirchhoff");
        let st_932 = solve_steady_layered_wall(
            &[c932_layer],
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: t_hot },
            WallFaceBoundary::Dirichlet { temperature_k: t_cold },
            &cfg,
            cx,
        )
        .expect("C93200 steady nonlinear Kirchhoff");

        // Exact piecewise-linear Kirchhoff integrals:
        // Ho 1978 knots across 300..550 K: (300,122),(350,130),(400,137),(500,149),(550,154)
        let k_int_260 = 0.5 * (122.0 + 130.0) * 50.0
            + 0.5 * (130.0 + 137.0) * 50.0
            + 0.5 * (137.0 + 149.0) * 100.0
            + 0.5 * (149.0 + 154.0) * 50.0;
        let q_exact_260 = k_int_260 / l_slab;
        // C93200 DKI knots: linear slope 0.10 W/(m K^2) across 293.15..573.15 K:
        // k(300)=64.685, k(550)=89.685 -> exact integral = 0.5*(64.685+89.685)*250
        let k_int_932 = 0.5 * (64.685 + 89.685) * 250.0;
        let q_exact_932 = k_int_932 / l_slab;

        assert!(((st_260.indoor_flux_w_m2 - q_exact_260) / q_exact_260).abs() < 2e-3);
        assert!(((st_932.indoor_flux_w_m2 - q_exact_932) / q_exact_932).abs() < 2e-3);
        assert!(st_260.relative_energy_balance_err < 1e-10);
        assert!(st_932.relative_energy_balance_err < 1e-10);
        assert!(st_260.indoor_flux_w_m2 > 1.75 * st_932.indoor_flux_w_m2);
        // dk/dT > 0 makes T(x) concave down -> midplane strictly above linear midpoint 425 K!
        assert!(st_260.cell_temperatures_k[19] > 428.0);
        assert!(st_932.cell_temperatures_k[19] > 432.0);

        // 2. Transient SDIRK2 diffusion through a 25 mm slab (C26000 DKI vs C93200 DKI):
        //    C26000 thermal diffusivity alpha = 121/(8550*377) = 3.754e-5 m^2/s vs
        //    C93200 thermal diffusivity alpha = 64/(8830*380) = 1.907e-5 m^2/s (~1.97x ratio!).
        let make_tr_layer = |name: &str, pack: &NormalizedPack, base_q: QueryPoint| EnvelopeLayerSpec {
            name: name.into(),
            thickness_m: 0.025,
            cells: 20,
            pack: pack.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::DensityTimesSpecificHeat {
                density_key: rho_key.clone(),
                specific_heat_key: cp_key.clone(),
            },
            base_query: base_q,
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let init_20 = vec![293.15_f64; 20];
        let step_bcs = |_: f64| {
            (
                WallFaceBoundary::Dirichlet { temperature_k: 373.15 },
                WallFaceBoundary::Dirichlet { temperature_k: 293.15 },
            )
        };
        let tr_260 = solve_transient_layered_wall(
            &[make_tr_layer("c26000", &c260_dki, eng_ref_q(293.15))],
            1.0,
            &init_20,
            0.5,
            20,
            step_bcs,
            &cfg,
            cx,
        )
        .expect("C26000 transient");
        let tr_260_replay = solve_transient_layered_wall(
            &[make_tr_layer("c26000", &c260_dki, eng_ref_q(293.15))],
            1.0,
            &init_20,
            0.5,
            20,
            step_bcs,
            &cfg,
            cx,
        )
        .expect("C26000 transient replay");
        assert_eq!(tr_260.final_temperatures_k, tr_260_replay.final_temperatures_k);
        assert_eq!(
            tr_260.cumulative_outdoor_energy_j.to_bits(),
            tr_260_replay.cumulative_outdoor_energy_j.to_bits()
        );

        let tr_932 = solve_transient_layered_wall(
            &[make_tr_layer("c93200", &c932_dki, eng_ref_q(293.15))],
            1.0,
            &init_20,
            0.5,
            20,
            step_bcs,
            &cfg,
            cx,
        )
        .expect("C93200 transient");
        assert!(tr_260.cumulative_relative_energy_err < 1e-10);
        assert!(tr_932.cumulative_relative_energy_err < 1e-10);
        assert!(
            tr_260.cumulative_outdoor_energy_j > 2.0 * tr_932.cumulative_outdoor_energy_j,
            "C26000 outflow {:.1} J should exceed 2x C93200 outflow {:.1} J",
            tr_260.cumulative_outdoor_energy_j,
            tr_932.cumulative_outdoor_energy_j
        );

        // 3. Strict missing-Cp transient refusals: C28000 DKI i.5 (no Cp scalar) and C51000 NIST Mono 177
        //    (Cv model only, no isobaric Cp) MUST refuse transient heat-capacity solves!
        let err_c280 = solve_transient_layered_wall(
            &[make_tr_layer("c28000-no-cp", &c280_dki, eng_ref_q(293.15))],
            1.0,
            &init_20,
            0.5,
            5,
            step_bcs,
            &cfg,
            cx,
        )
        .expect_err("C28000 missing Cp must refuse transient solve");
        assert!(matches!(
            err_c280,
            BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
        ));

        let q_c510_nom = with_dimless(
            QueryPoint::new(),
            &[
                ("tin-mass-fraction", 0.05),
                ("phosphorus-mass-fraction", 0.002),
                ("cold-work-percent", 0.0),
                ("engineering-reference-model", 1.0),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), 295.0)
        .unwrap();
        let err_c510 = solve_transient_layered_wall(
            &[make_tr_layer("c51000-no-cp", &c510_te, q_c510_nom)],
            1.0,
            &init_20,
            0.5,
            5,
            step_bcs,
            &cfg,
            cx,
        )
        .expect_err("C51000 Cv-only pack must refuse isobaric Cp transient solve");
        assert!(matches!(
            err_c510,
            BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
        ));

        println!(
            "m08_thermal: steady_q(C26000={:.0} vs C93200={:.0} W/m2, Tmid={:.2}/{:.2} K) | transient_Qout(C26000={:.0} vs C93200={:.0} J, bal_err={:.2e}/{:.2e})",
            st_260.indoor_flux_w_m2,
            st_932.indoor_flux_w_m2,
            st_260.cell_temperatures_k[19],
            st_932.cell_temperatures_k[19],
            tr_260.cumulative_outdoor_energy_j,
            tr_932.cumulative_outdoor_energy_j,
            tr_260.cumulative_relative_energy_err,
            tr_932.cumulative_relative_energy_err,
        );
    });

    // 4. Cooperative cancellation check on transient solver.
    let cancel_err = {
        let gate = CancelGate::new_clock_free();
        gate.request();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let key = StreamKey {
                seed: 0x809,
                kernel_id: 0x809,
                tile: 0,
                iteration: 0,
            };
            let cancelled_cx =
                Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            solve_transient_layered_wall(
                &[EnvelopeLayerSpec {
                    name: "c93200-cancel".into(),
                    thickness_m: 0.025,
                    cells: 10,
                    pack: c932_dki,
                    conductivity_key: k_key,
                    capacity_source: LayerHeatCapacitySource::DensityTimesSpecificHeat {
                        density_key: rho_key,
                        specific_heat_key: cp_key,
                    },
                    base_query: eng_ref_q(293.15),
                    temperature_axis: None,
                    selection: SelectionPolicy::SingleClaimOnly,
                    contact_resistance_after_m2_k_w: 0.0,
                }],
                1.0,
                &vec![293.15; 10],
                0.5,
                10,
                |_| {
                    (
                        WallFaceBoundary::Dirichlet { temperature_k: 373.15 },
                        WallFaceBoundary::Dirichlet { temperature_k: 293.15 },
                    )
                },
                &EnvelopeSolveConfig::default(),
                &cancelled_cx,
            )
        })
    }
    .expect_err("cancelled solve must refuse");
    assert!(matches!(cancel_err, BuildingEnvelopeError::Cancelled));
}

#[test]
fn m08_bearing_bronze_ordered_interfaces_lubrication_contrast_and_bulk_friction_refusals() {
    let store = build_reopened_m08_store("bearing-interfaces");

    // 1. CRITICAL M08 RULE: bulk bearing bronze (C93200 DKI & CDA) alone MUST NEVER admit
    //    friction, contact, wear, or bearing life!
    let c932_dki = load_pack(&store, C93200_DKI);
    let c932_cda = load_pack(&store, C93200_CDA);
    let cof_key = PropertyKey::new("kinetic-friction-coefficient", Dims::NONE);
    let static_cof_key = PropertyKey::new("static-friction-coefficient", Dims::NONE);
    let wear_key = PropertyKey::new("wear-rate", Dims::NONE);
    let life_key = PropertyKey::new("bearing-life", Dims::NONE);

    for bad_key in [&cof_key, &static_cof_key, &wear_key, &life_key] {
        assert!(
            c932_dki
                .claims()
                .query_typed(bad_key, &eng_ref_q(293.15), SelectionPolicy::SingleClaimOnly)
                .is_err(),
            "bulk C93200 DKI must refuse {}",
            bad_key.name()
        );
        assert!(
            c932_cda
                .claims()
                .query_typed(bad_key, &c93200_cda_q(293.15), SelectionPolicy::SingleClaimOnly)
                .is_err(),
            "bulk C93200 CDA must refuse {}",
            bad_key.name()
        );
    }

    // 2. Ordered Kowalski (2025) EN-GJL-250 / GBZ12 (CuSn12) tin bearing bronze interfaces:
    //    dry vs starved Hipospec GL-5 75A/90 gear oil (n=3 replicates, exact sample SD).
    let kow_dry = load_iface(&store, IFACE_KOWALSKI_DRY);
    let kow_oil = load_iface(&store, IFACE_KOWALSKI_OIL);
    assert_eq!(kow_dry.surface_a().material.chemistry, "EN-GJL-250 gray cast iron");
    assert_eq!(kow_dry.surface_b().material.chemistry, "GBZ12 (CuSn12) tin bearing bronze");
    assert_eq!(kow_dry.medium(), "dry-unlubricated-contact");
    assert_eq!(kow_oil.medium(), "starved-lubrication-hipospec-gl5-75a90-oil");

    // Swapping surface_a and surface_b must change the ordered InterfaceSystemCard content hash!
    let swapped = InterfaceSystemCard::assemble(
        kow_dry.surface_b().clone(),
        kow_dry.surface_a().clone(),
        kow_dry.context().clone(),
        kow_dry.claims().clone(),
        vec![],
    )
    .expect("assemble swapped interface");
    assert_ne!(kow_dry.content_hash(), swapped.content_hash());

    let q_dry = QueryPoint::new()
        .with("normal_force", 120.0)
        .unwrap()
        .with("sliding_speed", 0.5)
        .unwrap()
        .with("test_duration", 1200.0)
        .unwrap()
        .with("lubricant_mass", 0.0)
        .unwrap()
        .with("source_ambient_temperature_known", 0.0)
        .unwrap();
    let q_oil = QueryPoint::new()
        .with("normal_force", 120.0)
        .unwrap()
        .with("sliding_speed", 0.5)
        .unwrap()
        .with("test_duration", 3600.0)
        .unwrap()
        .with("lubricant_mass", 3.0e-5)
        .unwrap()
        .with("source_ambient_temperature_known", 0.0)
        .unwrap();

    let ans_dry = kow_dry
        .claims()
        .query_typed(&cof_key, &q_dry, SelectionPolicy::SingleClaimOnly)
        .expect("Kowalski dry COF");
    let ans_oil = kow_oil
        .claims()
        .query_typed(&cof_key, &q_oil, SelectionPolicy::SingleClaimOnly)
        .expect("Kowalski GL-5 oil COF");

    let mu_dry = ans_dry.evidence.value.value;
    let mu_oil = ans_oil.evidence.value.value;
    assert!((mu_dry - 0.186).abs() < 1e-12);
    assert!((mu_oil - (0.067 + 0.063 + 0.063) / 3.0).abs() < 1e-12);
    match ans_dry.evidence.value.uncertainty {
        UncertaintyModel::Range { half_width, relative } => {
            assert!(!relative);
            assert!((half_width - 0.014106735979665885).abs() < 1e-12);
        }
        other => panic!("expected absolute Range SD on dry COF, got {other:?}"),
    }
    match ans_oil.evidence.value.uncertainty {
        UncertaintyModel::Range { half_width, relative } => {
            assert!(!relative);
            assert!((half_width - 0.002309401076758503).abs() < 1e-12);
        }
        other => panic!("expected absolute Range SD on oil COF, got {other:?}"),
    }

    // Frictional power dissipation P = mu * F_n * v (120 N, 0.5 m/s): starved GL-5 cuts heat 2.89x!
    let p_dry_w = mu_dry * 120.0 * 0.5;
    let p_oil_w = mu_oil * 120.0 * 0.5;
    assert!((p_dry_w - 11.16).abs() < 1e-9);
    assert!((p_oil_w - 3.86).abs() < 1e-9);
    assert!(p_dry_w / p_oil_w > 2.85 && p_dry_w / p_oil_w < 2.93);

    // Out-of-domain load/speed/lubricant-mass and unmeasured static-COF/wear/life must refuse!
    let q_ood_load = QueryPoint::new()
        .with("normal_force", 200.0)
        .unwrap()
        .with("sliding_speed", 0.5)
        .unwrap()
        .with("test_duration", 1200.0)
        .unwrap()
        .with("lubricant_mass", 0.0)
        .unwrap()
        .with("source_ambient_temperature_known", 0.0)
        .unwrap();
    assert!(kow_dry.claims().query_typed(&cof_key, &q_ood_load, SelectionPolicy::SingleClaimOnly).is_err());
    assert!(kow_dry.claims().query_typed(&static_cof_key, &q_dry, SelectionPolicy::SingleClaimOnly).is_err());
    assert!(kow_dry.claims().query_typed(&wear_key, &q_dry, SelectionPolicy::SingleClaimOnly).is_err());
    assert!(kow_oil.claims().query_typed(&life_key, &q_oil, SelectionPolicy::SingleClaimOnly).is_err());

    // 3. NASA TN D-2223 SAE 4340 / high-lead bearing bronze (70Cu-26Pb-4Sn) hexane journal interface.
    let nasa_journal = load_iface(&store, IFACE_NASA_JOURNAL_ID);
    assert_eq!(nasa_journal.medium(), "hexane");
    let q_nasa = QueryPoint::new()
        .with("journal_rotation_frequency", 250.0)
        .unwrap()
        .with("journal_surface_speed", 32.6136)
        .unwrap()
        .with("time_at_maximum_speed_and_load", 1800.0)
        .unwrap()
        .with("total_test_time", 5400.0)
        .unwrap()
        .with("bearing_inside_diameter", 0.0381)
        .unwrap()
        .with("bearing_length", 0.0381)
        .unwrap()
        .with("room_temperature_diametral_clearance", 0.0000381)
        .unwrap()
        .with("journal_surface_finish_rms", 0.0000002)
        .unwrap()
        .with("hexane_inlet_gauge_pressure", 68947.57293168361)
        .unwrap()
        .with("hexane_inlet_hole_diameter", 0.003175)
        .unwrap()
        .with("hexane_dynamic_viscosity_at_source_reference_temperature", 0.000296474563606239)
        .unwrap()
        .with("hexane_viscosity_reference_temperature", 297.0388888888889)
        .unwrap()
        .with("source_groove_type_figure_2a", 1.0)
        .unwrap();
    let max_load_pa = nasa_journal
        .claims()
        .query_typed(
            &PropertyKey::new("maximum-demonstrated-unit-bearing-load", Pressure::DIMS),
            &q_nasa,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("NASA TN D-2223 max unit load")
        .evidence
        .value
        .value;
    assert!((max_load_pa - 220.0 * 6894.7572931683608).abs() < 1e-6);
    // Screening load deck carries no friction coefficient or wear rate -> must refuse!
    assert!(nasa_journal.claims().query_typed(&cof_key, &q_nasa, SelectionPolicy::SingleClaimOnly).is_err());

    // 4. Bougoffa (2024) 100Cr6 bearing steel / CuZn37Pb2 leaded brass dry & Neutral-100 oil interfaces.
    let boug_dry = load_iface(&store, IFACE_BOUGOFFA_DRY);
    let boug_oil = load_iface(&store, IFACE_BOUGOFFA_OIL);
    let q_bd = |f_n: f64| {
        QueryPoint::new()
            .with("normal_force", f_n)
            .unwrap()
            .with("T", 293.15)
            .unwrap()
            .with("test_duration", 1800.0)
            .unwrap()
            .with("ball_diameter", 0.006)
            .unwrap()
            .with("source_sliding_speed_within_0p30_to_0p50_ms_unstated", 1.0)
            .unwrap()
    };
    let mu_b25 = boug_dry
        .claims()
        .query_typed(&cof_key, &q_bd(25.0), SelectionPolicy::SingleClaimOnly)
        .expect("25 N")
        .evidence
        .value
        .value;
    let mu_b100 = boug_dry
        .claims()
        .query_typed(&cof_key, &q_bd(100.0), SelectionPolicy::SingleClaimOnly)
        .expect("100 N")
        .evidence
        .value
        .value;
    assert!((mu_b25 - 0.39).abs() < 1e-12 && (mu_b100 - 0.28).abs() < 1e-12);
    // Unprinted intermediate 50 N load must refuse rather than interpolate!
    assert!(boug_dry.claims().query_typed(&cof_key, &q_bd(50.0), SelectionPolicy::SingleClaimOnly).is_err());

    let q_bo = |t_k: f64| {
        QueryPoint::new()
            .with("T", t_k)
            .unwrap()
            .with("normal_force", 50.0)
            .unwrap()
            .with("sliding_speed", 0.40)
            .unwrap()
            .with("test_duration", 1800.0)
            .unwrap()
    };
    let mu_oil_50c = boug_oil
        .claims()
        .query_typed(&cof_key, &q_bo(323.15), SelectionPolicy::SingleClaimOnly)
        .expect("50 C")
        .evidence
        .value
        .value;
    let mu_oil_200c = boug_oil
        .claims()
        .query_typed(&cof_key, &q_bo(473.15), SelectionPolicy::SingleClaimOnly)
        .expect("200 C")
        .evidence
        .value
        .value;
    assert!((mu_oil_50c - 0.24).abs() < 1e-12 && (mu_oil_200c - 0.39).abs() < 1e-12);
    assert!(boug_oil.claims().query_typed(&cof_key, &q_bo(373.15), SelectionPolicy::SingleClaimOnly).is_err());

    println!(
        "m08_bearing_iface: Kowalski(EN-GJL-250/GBZ12 dry mu={:.3} P={:.2}W vs GL-5 oil mu={:.4} P={:.2}W, {:.2}x drop) | NASA_4340_PbBronze maxP={:.3}MPa | Bougoffa(25/100N={:.2}/{:.2}, oil 50/200C={:.2}/{:.2})",
        mu_dry, p_dry_w, mu_oil, p_oil_w, p_dry_w / p_oil_w, max_load_pa / 1e6, mu_b25, mu_b100, mu_oil_50c, mu_oil_200c
    );
}
